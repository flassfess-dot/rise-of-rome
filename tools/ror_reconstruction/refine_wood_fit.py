"""Fit the wooden superstructure with one shared displacement in bind space."""
import argparse
from shutil import copyfile

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree

from night_worker import save,sha
from refine_action_bundle import checked
from refine_cart_views import Kernels,light,gpu,project,compact
from refine_contact import detect
from refine_contours import distance_images,edge_faces
from refine_correct import schedule
from refine_guard_correct import triangle_ratios,soften
from refine_impact import sweep
from refine_silhouette_fit import metric,bound
from refine_source import output_folder,discover,ASSETS,PixelCentre
from refine_rim_contact import gaps
from refine_shaft_yoke import measure
from refine_waist_sources import cameras
from refine_rim_fit import Pair,read,smooth,stats
from refine_silhouette_basis import separating_margin
from refine_subframe import affine

MODELS={"chariot_archer":"spokes_v1248","chariot":"spokes_v1248","scythed_chariot":"clearance_v1253"}
EDIT=("Body","Rail","Upright","Trim","Shaft","Hitch","Brace","Frame","Drawbar","Deck")


class Wood(Pair):
    def __init__(self,k,src,seq,pack,f,tag,sk,*,driver=False,horse=False):
        self.k=k
        size=274 if driver else 368 if src.name=="scythed_chariot" else 324
        if horse:size=392 if src.name=='scythed_chariot' else 340
        self.s=size
        basis=np.stack([seq.orbit.basis(i,30) for i in range(32)])
        mask=tag=="Driver" if driver else np.isin(tag,EDIT)
        if horse:mask=np.char.startswith(tag,'Horse')
        self.mask=mask
        x=pack["base"]
        q=pack["points"]
        self.v=gpu(x[mask])
        self.orig=gpu(q[:,mask])
        self.rot=affine(sk,1)[:,mask,:,:3].contiguous()
        self.labels=tag[mask]
        self.rear=None
        if not driver and src.name=="chariot_archer":
            cam=cameras(seq)[0][24]
            proj=q[:,mask]@cam[:,:3].T+cam[:,3]
            u,w=proj[:,:,:2].transpose(2,0,1)
            self.rear=((u>36)&(u<116)&(w>51)&(w<81)).any(0)
        self.team=(self.labels=="Drawbar").any()
        self.prev=gpu(pack["shape"][:,mask])+self.v
        self.mesh=gpu(f,torch.int32)
        self.input=gpu(np.concatenate([x[None],q]))
        self.invert=gpu(np.cumsum(mask)-1,torch.long)
        self.whole=gpu(mask,torch.bool)
        self.n=len(self.v)
        _,tri=compact(x,f,mask)
        self.faces=gpu(tri,torch.int32)
        self.edges=gpu(edge_faces(tri),torch.int32)
        focus=[0.,38.,159.] if driver else [0.,-13.,104.]
        if horse:focus=[0.,-90.,82.]
        center=np.array(seq.orbit.anchor)+(basis@np.array(focus))[:,:2]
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

    def target(self,points,fine,limit,strength,margin=27.,width=37.):
        # Give more influence to projections that are deteriorating relative
        # to their own initial, fully occluded silhouette.
        pixels,z=self.raster(points)
        diff=((z!=0)^self.truth).sum((2,3),dtype=torch.float32)
        gap=diff-(self.union-self.ref)
        weight=1.+strength*((gap+margin)/width).clamp(0,2).square()
        g=torch.zeros_like(points)
        self.k.call("contour_priority",len(self.edges),32,len(g),pixels,self.edges,self.cams,z,self.sdf,g,
                      self.n,len(self.edges),self.s,float(limit),float(fine),weight.contiguous())
        return g/32.,diff

    def contacts(self,d):
        p=self.input.clone()
        if d.ndim==2:p[0,self.whole]+=d
        p[1:,self.whole]=self.pose(d)
        hits=detect(self.k,p,self.mesh)
        if not len(hits):return None
        faces=self.mesh[hits[:,1:]].long()
        active=self.whole[faces].any((1,2))
        if not active.any():return None
        f=faces[active]
        pairs=p[hits[active,0,None,None],f].cpu().numpy().astype(float)
        f=f[gpu(separating_margin(pairs[:,0],pairs[:,1])<.001,torch.bool)]
        if not len(f):return None
        return self.invert[f[self.whole[f]]].unique()


def filter_points(base,radius,k):
    ds,idx=cKDTree(base).query(base,k=k)
    weights=gpu(np.exp(-.5*(ds/radius)**2))
    weights=weights/weights.sum(1,keepdim=True)
    index=gpu(idx,torch.long)
    def run(x):
        return (weights[:,:,None]*x[index]).sum(1)
    return run


def repair(a,d,live,budget,steps):
    for _ in range(steps):
        corr=metric(a,a.v,a.v[None],(a.v+d)[None],live,True)[0]
        d=bound(d+.92*corr,budget)
    return d


@torch.no_grad()
def optimize(a,steps,cap):
    if steps<1 or cap<=0:raise ValueError("Invalid frame fit parameters")
    blur=smooth(a)
    xyz=a.v.cpu().numpy()
    spread=filter_points(xyz,3.8,28)
    near=filter_points(xyz,1.9,14)
    limit=np.full(len(xyz),cap)
    limit[a.labels=="Deck"]=0.
    limit[a.labels=="Frame"]=min(cap,1.5)
    limit[a.labels=="Body"]=min(cap,3.8)
    # The moving shoulder comes close to the drawbar between keys.
    # Keep the entire previously checked rigid part in its original shape.
    limit[a.labels=="Drawbar"]=0.
    budget=gpu(limit)[:,None]
    live=gpu(limit>0,torch.int32)
    d=torch.zeros_like(a.v)
    velocity=d.clone()
    best=d.clone()
    best_loss=float('inf')
    for it in range(steps+1):
        frac=it/steps
        if it%6==0 or it==steps:
            bad=a.contacts(d)
            if bad is not None:
                budget[bad]=torch.minimum(budget[bad],.38*d[bad].norm(dim=1,keepdim=True))
                d=repair(a,bound(d,budget),live,budget,5)
        if a.team and frac>.1:
            g,diff=a.target(a.pose(d),.15+2.86*frac,4.8-2.7*frac,4.+9.*frac)
        else:g,diff=a.forces(a.pose(d),fine=.15+2.86*frac,limit=4.8-2.7*frac)
        cost=diff-(a.union-a.ref)
        loss=diff.mean().item()
        if a.team:loss+=8.*(cost+15.).clamp_min(0.).mean().item()
        if it%18==0 or it==steps:
            print(it,"gain",round((a.union-a.ref).mean().item()-diff.mean().item(),2),"retreat",int(cost.max().item()),"budget",
                  round(budget.mean().item(),2),"bad",0 if bad is None else len(bad),flush=True)
        if loss<best_loss and (it%6==0 or it==steps):
            best=d.clone()
            best_loss=loss
        if it==steps:break
        g=(a.rot.transpose(-1,-2)@g[...,None])[...,0].mean(0)
        for _ in range(2 if frac<.3 else 1):g=blur(g)
        g=spread(g) if frac<.40 else near(g)
        velocity=velocity*.61+.39*g
        step=.235*(1-frac)**1.17+.002
        update=blur(velocity/(.003+velocity.norm(dim=1,keepdim=True)))
        d=bound(d-step*update,budget)
        d=d+(.095*(1-frac)+.004)*(blur(d)-d)+(.18*(1-frac)+.003)*(near(d)-d)
        d=repair(a,d,live,budget,7)
    d=repair(a,bound(best,budget),live,budget,160)
    if a.rear is not None:
        # Keep the direction of the opening between rails as the hips alternate.
        factor=.32+.68*soften(a.faces.long(),gpu(a.rear,torch.bool),4)
        d=d*factor[:,None]
    return secure(a,d,budget,live)


def secure(a,d,budget,live):
    """Keep the original signed areas in the bind pose, controls and animated poses."""
    ref=torch.cat([a.v[None],a.prev])
    cols=torch.arange(a.n,device=d.device)
    faces=a.faces.long()
    edges=a.edges[:,:2].long()
    for attempt in range(10):
        for _ in range(120):
            shift=metric(a,ref,ref,ref+d,live,False)
            worst=shift.square().sum(-1).argmax(0)
            d=bound(d+.92*shift[worst,cols],budget)
        r,l=triangle_ratios(torch.cat([ref,a.orig]),torch.cat([ref+d,a.pose(d)]),faces,edges)
        low=(r<.495).any(0)
        stretch=((l<.74)|(l>1.26)).any(0)
        bad=torch.zeros(a.n,dtype=torch.bool,device=d.device)
        bad[faces[low]]=True
        bad[edges[stretch]]=True
        hit=a.contacts(d)
        if hit is not None:bad[hit]=True
        if not bad.any():
            return d,dict(area=r.min().item(),short=l.min().item(),long=l.max().item())
        print("local rollback",attempt,bad.sum().item(),flush=True)
        falloff=.5+.5*soften(faces,bad,4)
        budget=torch.minimum(budget,torch.where(falloff[:,None]<1.,falloff[:,None]*d.norm(dim=1,keepdim=True),budget))
        d=bound(d,budget)
    raise ValueError("Check body contact or distortion")


def sockets(p,f,tag):
    """Minimum distances from the mating rings to the two poles (source px)."""
    poles=np.flatnonzero(tag=="Shaft")[:604].reshape(2,302)
    points=p[0]
    values=[]
    for j in range(2):
        v=points[poles[j]]
        cells=f[np.isin(f[:,0],poles[j])]
        m=trimesh.Trimesh(v,np.searchsorted(poles[j],cells),process=False)
        ix=np.flatnonzero(tag=="Hitch").reshape(2,-1)[j]
        end=np.r_[ix[-14:-2],ix[-1]]
        pieces=[end]
        if (tag=="Brace").any():
            b=np.flatnonzero(tag=="Brace").reshape(2,-1)[j]
            pieces.append(np.r_[b[:12],b[-2]])
            tips=np.flatnonzero(tag=="Shaft")[604:].reshape(2,98)[j]
            pieces.append(tips[:12])
        for a in pieces:values.append(float(trimesh.proximity.closest_point_naive(m,points[a])[1].min()))
    return values


def proof(k,v,f,p,pack,sk,tag):
    mesh=trimesh.Trimesh(v,f,process=False)
    if not mesh.is_volume or not np.isfinite(p).all():raise ValueError("Check geometry")
    if not np.allclose(schedule(45,len(pack["shape"])),pack["weights"],atol=1.e-7):raise ValueError("Check timing")
    results={}
    if (tag=="Shaft").any() and (tag=="Hitch").any():
        seat=sockets(p,f,tag)
        before=np.max(measure(pack["points"],tag),axis=1)
        after=np.max(measure(p,tag),axis=1)
        print("joints",seat,after,flush=True)
        if min(seat)<.01 or max(seat)>1. or (after>before+.12).any():raise ValueError("Check shaft joints")
        results.update(seat=seat,yoke_before=before.tolist(),yoke_after=after.tolist())
    hits=sweep(k,mesh,sk,pack["shape"],128)
    near=None
    if len(hits):
        margin=np.vstack(list(gaps(v,f,sk,pack["shape"],hits)))
        near=float(margin.min())
        print("sweep",len(hits),near,tag[f[hits[margin.min(1)<=0,1:],0]][:6],flush=True)
        if not (margin>0.).all():raise ValueError("Unresolved separation")
    return dict(sampled=5760,signals=len(hits),narrow=len(hits)*17,minimum=near,**results)


def fit(k,name,dest,steps,cap):
    src=output_folder(MODELS[name],name)
    checked(src,"result.json")
    pack,f,tag,sk=read(src)
    seq=PixelCentre(discover(ASSETS)[name])
    pair=Wood(k,src,seq,pack,f,tag,sk)
    before=stats(pair,torch.zeros_like(pair.v))
    d,limits=optimize(pair,steps,cap)
    after=stats(pair,d)
    print(name,after,limits,flush=True)
    if after["gain"]<=0:raise ValueError("Check frame surface")
    mask=pair.mask
    v=pack["base"].copy()
    v[mask]+=d.cpu().numpy()
    p=pack["points"].copy()
    p[:,mask]=pair.pose(d).cpu().numpy()
    del pair
    torch.cuda.empty_cache()
    result=proof(k,v,f,p,pack,sk,tag)
    print(name,result,flush=True)
    dest.mkdir(exist_ok=False,parents=True)
    for file in ("skin.npz","standing.npz"):copyfile(src/file,dest/file)
    np.savez(dest/"surface.npz",v=v,f=f)
    np.savez(dest/"correction.npz",**dict(pack,points=p,base=v))
    save(dest/"result.json",dict(parent=src.parent.name,source=sha(src/"result.json"),before=before,after=after,
         proof=result,limits=limits,steps=steps,cap=cap,files={p.name:sha(p) for p in dest.iterdir()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dest")
    parser.add_argument("names",nargs="+",choices=list(MODELS))
    parser.add_argument("--steps",type=int,default=86)
    parser.add_argument("--cap",type=float,default=5.75)
    args=parser.parse_args()
    light()
    k=Kernels()
    for name in args.names:fit(k,name,output_folder(args.dest,name),args.steps,args.cap)