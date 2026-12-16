"""Evaluate the rotating pair in the depth buffer of the other actual, moving objects."""
import argparse
from shutil import copyfile

import numpy as np
import torch
import trimesh

from night_worker import save,sha
from refine_action_bundle import checked
from refine_cart_views import Kernels,light,gpu,project,compact
from refine_contact import detect
from refine_contours import distance_images,edge_faces
from refine_correct import schedule
from refine_fit import Skin
from refine_guard_correct import triangle_ratios,soften
from refine_impact import sweep
from refine_rolling import controls
from refine_silhouette_fit import metric,bound
from refine_source import output_folder,discover,ASSETS,PixelCentre


MODELS={"chariot_archer":"body_v1230","chariot":"socket_v1179","scythed_chariot":"thread_v1140"}


def read(src):
    with np.load(src/"correction.npz") as pack:pack=dict(pack)
    with np.load(src/"surface.npz") as p:f=p["f"]
    tag=np.load(src/"standing.npz")["roles"]
    return pack,f,tag,Skin.load(src/"skin.npz")


class Pair:
    def __init__(self,k,src,seq,pack,f,tag,sk,size=240):
        self.k=k
        self.s=size
        basis=np.stack([seq.orbit.basis(i,30) for i in range(32)])
        sides=controls(sk)
        mask=np.char.startswith(tag,"Wheel.")
        self.mask=mask
        x=pack["base"]
        q=pack["points"]
        self.joints=sk.ids[mask,0]
        if (not np.isin(self.joints,sides).all() or not (sk.weights[mask,0]>.99999).all()
                or np.any(np.abs(pack["shape"][:,mask])>1.e-7)):
            raise ValueError("Check wheel weights")
        self.v=gpu(x[mask])
        self.orig=gpu(q[:,mask])
        self.rot=gpu(sk.world[:,self.joints])
        self.center=gpu(sk.joints[self.joints])
        self.n=len(self.v)
        _,tri=compact(x,f,mask)
        self.faces=gpu(tri,torch.int32)
        self.edges=gpu(edge_faces(tri),torch.int32)
        center=np.array(seq.orbit.anchor)+(basis@sk.joints[sides].mean(0))[:,:2]
        lo=np.rint(center).astype(int)-size//2
        offset=np.array(seq.orbit.anchor)-lo
        self.cams=gpu(np.concatenate([basis,np.column_stack([offset,np.zeros(32)])[:,:,None]],axis=2))
        rest,fg=compact(q,f,~mask)
        fixed=gpu(rest)
        faces=gpu(fg,torch.int32)
        self.fixed=torch.empty((len(q),32,size,size),device="cuda",dtype=torch.int32)
        self.sdf=torch.empty_like(self.fixed,dtype=torch.float32)
        for t in range(len(q)):
            _,z=project(k,fixed[t:t+1],faces,self.cams,size)
            self.fixed[t]=z[0]
            alpha=np.stack([np.asarray(seq.frame(d,t).getchannel("A").crop((u,v,u+size,v+size))) for d,(u,v) in enumerate(lo)])
            distance_images(k,alpha,self.sdf[t])
        self.truth=self.sdf<0
        self.ref,self.union,self.off,self.over=self.counts(self.orig)
        print(src.name,"extra",round(self.over.mean().item(),1),"lost",round(self.off.mean().item(),1),flush=True)

    def pose(self,delta):
        return (self.orig+(self.rot@delta[None,:,:,None])[...,0]).contiguous()

    def raster(self,points):
        n=self.n
        t=len(points)
        pixels=torch.empty((t,32,n,3),device="cuda")
        z=self.fixed.clone()
        self.k.call("project",n,32,t,points,self.cams,pixels,n)
        self.k.call("depth",len(self.faces),32,t,pixels,self.faces,z,n,len(self.faces),self.s)
        return pixels,z

    def counts(self,points):
        _,z=self.raster(points)
        hit=(z!=0)
        def total(x):return x.sum((2,3),dtype=torch.float32)
        a=total(hit&self.truth)
        b=total(hit|self.truth)
        lost=total(~hit&self.truth)
        excess=total(hit&~self.truth&(self.fixed==0))
        return a,b,lost,excess

    def forces(self,points,fine=2.,limit=2.):
        pixels,z=self.raster(points)
        g=torch.zeros_like(points)
        self.k.call("contour",len(self.edges),32,len(g),pixels,self.edges,self.cams,z,self.sdf,g,
                      self.n,len(self.edges),self.s,float(limit),float(fine))
        diff=((z!=0)^self.truth).sum((2,3),dtype=torch.float32)
        return g/32.,diff


def stats(a,d):
    q=a.pose(d)
    z=q[:,:,2].amin(1)
    r,l=triangle_ratios(a.v[None],(a.v+d)[None],a.faces.long(),a.edges[:,:2].long())
    x,y,_,ex=a.counts(q)
    change=(a.union-a.ref)-(y-x)
    return dict(gain=change.mean().item(),won=(change>0).sum().item(),lost=(change<0).sum().item(),
                extra=ex.mean().item(),min=z.min().item(),max=z.max().item(),
                size=d.norm(dim=1).max().item(),area=r.min().item(),short=l.min().item(),long=l.max().item())


def smooth(a):
    s,t=a.edges[:,:2].long().T
    i,j=torch.cat([s,t]),torch.cat([t,s])
    count=torch.bincount(i,minlength=a.n).clamp_min(1)[:,None]
    def run(v):
        return .5*v+.5*torch.zeros_like(v).index_add_(0,i,v[j])/count
    return run



def constrain_outer(a,name):
    # Smooth, circular tread. On the archer a slight eccentricity is also present
    # in the sprite. Reduce it to half a pixel rather than exaggerating it.
    archer=name=="chariot_archer"
    offset=a.v.new_tensor([.089,-.99]) if archer else a.v.new_zeros(2)
    old=45.92 if archer else (47.455 if name=="chariot" else 47.395)
    local=a.v-a.center
    radial=local[:,1:]-offset
    r=radial.norm(dim=1,keepdim=True)
    mask=(r>old-1.6)&(local[:,:1].abs()<6.)
    weight=((r-old+1.6)/1.3).clamp(0,1)*mask
    def constrain(d):
        radius=old+(.065 if archer else .037)
        v=local[:,1:]+d[:,1:]-.59*offset
        rv=v.norm(dim=1,keepdim=True).clamp_min(.01)
        target=torch.minimum(rv,rv.new_tensor(radius))
        target+=weight*(r+.035-target)
        shift=(target/rv-1.)*v
        return torch.cat([d[:,:1],d[:,1:]+shift*mask],dim=1)
    return constrain


def neighbourhood(v):
    from scipy.spatial import cKDTree
    ds,idx=cKDTree(v.cpu().numpy()).query(v.cpu().numpy(),k=15)
    weight=gpu(np.exp(-.5*(ds/.92)**2))
    weight=weight/weight.sum(1,keepdim=True)
    row=gpu(idx,torch.long)
    def run(x):
        return (weight[:,:,None]*x[row]).sum(1)
    return run


@torch.no_grad()
def optimize(a,steps,cap,name):
    """Accumulate the inverse-rotated contour pressure in one bind pose."""
    if steps<1 or cap<=0:raise ValueError("Invalid wheel fit parameters")
    border=constrain_outer(a,name)
    relax=neighbourhood(a.v)
    blur=smooth(a)
    local=a.v-a.center
    r=local[:,1:].norm(dim=1)
    avail=((r-9.5)/6.).clamp(0,1)*((9.-local[:,0].abs())/4).clamp(0,1)
    budget=cap*avail[:,None]
    movable=(avail>0).int()
    d=torch.zeros_like(a.v)
    velocity=d.clone()
    best=d.clone()
    best_loss=float('inf')
    for it in range(steps+1):
        frac=it/steps
        g,diff=a.forces(a.pose(d),fine=1.6-.99*min(frac*2.,1.))
        if it==steps:
            print(it,{k:round(v,3) for k,v in stats(a,d).items()},flush=True)
        loss=diff.mean().item()
        if loss<best_loss:
            best=d.clone()
            best_loss=loss
        if it==steps:break
        g=(a.rot.transpose(-1,-2)@g[...,None])[...,0].mean(0)
        for _ in range(3 if frac<.32 else 1):g=blur(g)
        velocity=velocity*.68+.32*g
        step=.122*(1-frac)**1.35+.002
        update=blur(velocity/(.003+velocity.norm(dim=1,keepdim=True)))
        d=bound(d-step*update,budget)
        d=d+(.13*(1-frac)+.004)*(blur(d)-d)
        d=d+(.21*(1-frac)+.006)*(relax(d)-d)
        d=border(d)
        for _ in range(6):
            d=bound(d+.84*metric(a,a.v,a.v[None],(a.v+d)[None],movable,True)[0],budget)
    for _ in range(72):
        best=bound(best+.87*metric(a,a.v,a.v[None],(a.v+best)[None],movable,True)[0],budget)
    # A positive local Jacobian is insufficient for the inward edges near
    # a spoke. Roll back only the colliding patch, with a smooth transition.
    for _ in range(12):
        hits=detect(a.k,(a.v+best)[None],a.faces)
        if not len(hits):return best
        bad=torch.zeros(a.n,dtype=torch.bool,device=best.device)
        bad[a.faces[hits[:,1:]].long()]=True
        falloff=.25+.75*soften(a.faces.long(),bad,4)
        budget=torch.minimum(budget,torch.where(falloff[:,None]<1.,falloff[:,None]*best.norm(dim=1,keepdim=True),budget))
        best=bound(best,budget)
        for _ in range(120):
            best=bound(best+.87*metric(a,a.v,a.v[None],(a.v+best)[None],movable,True)[0],budget)
    raise ValueError("Check spoke contacts")


def check(k,mesh,sk,pack,mask):
    if not mesh.is_volume:raise ValueError("Open wheel")
    if not np.allclose(schedule(45,len(pack["shape"])),pack["weights"],atol=1.e-7):raise ValueError("Check timing")
    hits=sweep(k,mesh,sk,pack["shape"],128)
    wheel=mask[mesh.faces[:,0]]
    if np.any(wheel[hits[:,1:]]):raise ValueError("Check moving wheel contact")
    return dict(samples=45*128,wheel_hits=0,other_signals=len(hits))


def fit(k,name,dest,steps,cap):
    src=output_folder(MODELS[name],name)
    checked(src,"result.json")
    pack,f,tag,sk=read(src)
    seq=PixelCentre(discover(ASSETS)[name])
    pair=Pair(k,src,seq,pack,f,tag,sk)
    before=stats(pair,torch.zeros_like(pair.v))
    d=optimize(pair,steps,cap,name)
    after=stats(pair,d)
    print(name,after,flush=True)
    if after["gain"]<=0 or after["area"]<.50 or after["short"]<.74 or after["long"]>1.26:
        raise ValueError("Check wheel surface")
    mask=pair.mask
    v=pack["base"].copy()
    v[mask]+=d.cpu().numpy()
    p=pack["points"].copy()
    p[:,mask]=pair.pose(d).cpu().numpy()
    if not np.isfinite(p).all():raise ValueError("Invalid positions")
    del pair
    torch.cuda.empty_cache()
    mesh=trimesh.Trimesh(v,f,process=False)
    proof=check(k,mesh,sk,pack,mask)
    print(name,proof,flush=True)
    dest.mkdir(exist_ok=False,parents=True)
    for file in ("skin.npz","standing.npz"):copyfile(src/file,dest/file)
    np.savez(dest/"surface.npz",v=v,f=f)
    np.savez(dest/"correction.npz",**dict(pack,points=p,base=v))
    save(dest/"result.json",dict(parent=src.parent.name,source=sha(src/"result.json"),before=before,after=after,
         proof=proof,steps=steps,cap=cap,files={p.name:sha(p) for p in dest.iterdir()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dest")
    parser.add_argument("names",nargs="+",choices=list(MODELS))
    parser.add_argument("--steps",type=int,default=75)
    parser.add_argument("--cap",type=float,default=1.65)
    args=parser.parse_args()
    light()
    k=Kernels()
    for name in args.names:fit(k,name,output_folder(args.dest,name),args.steps,args.cap)