"""Fair the flanks below the shafts without changing visible outlines or ground contact."""
import argparse
from shutil import copyfile

import numpy as np
import torch

from night_worker import save,sha
from refine_action_bundle import checked
from refine_cart_views import Kernels,light,gpu,project
from refine_contours import edge_faces
from refine_guard_correct import triangle_ratios,soften
from refine_passenger_fit import prove,repair,secure
from refine_rim_fit import read
from refine_silhouette_fit import bound
from refine_source import output_folder,discover,ASSETS,PixelCentre
from refine_steed_forehead import Forehead
from refine_subframe import affine


def smoothstep(t):
    x=np.clip(t,0.,1.)
    return x*x*(3.-2.*x)


def sides(q,labels):
    x,y,z=q[0].T
    # Stay off the breastplate, tail, legs and the middle of the back.
    width=smoothstep((np.abs(x)-10.)/10.)
    length=smoothstep((y+120.)/11.)*smoothstep((-y-8.)/15.)
    height=smoothstep((z-70.)/12.)*smoothstep((122.-z)/12.)
    return (labels=="Horse")*width*length*height


class Patch(Forehead):
    def __init__(self,k,src,pack,f,tag,sk):
        self.k=k
        x=pack["base"]
        q=pack["points"]
        self.strength=sides(q,tag)
        if src.name=="chariot_archer":
            bridge=output_folder("haunch_v1215",src.name)
            rear=np.load(bridge/"bridge.npz")["b"]
            if len(rear)!=8885:raise ValueError("Check rear registration")
            self.strength[-len(rear):]=0.
        close=self.strength>.001
        cells=close[f].any(1)
        selected=np.unique(f[cells])
        self.mask=mask=np.isin(np.arange(len(x)),selected)
        self.n=len(selected)
        self.locked=torch.zeros(self.n,device='cuda',dtype=torch.bool)
        self.v=gpu(x[mask])
        self.orig=gpu(q[:,mask])
        self.rot=affine(sk,1)[:,mask,:,:3].contiguous()
        self.prev=gpu(pack["shape"][:,mask])+self.v
        self.faces=gpu(np.searchsorted(selected,f[cells]),torch.int32)
        edges=edge_faces(f[tag[f[:,0]]=="Horse"])
        local=edges[close[edges[:,:2]].any(1)]
        self.edges=gpu(np.searchsorted(selected,local),torch.int32)
        self.w=gpu(pack["weights"])
        self.proj=(self.w.T@self.w+.08*torch.eye(self.w.shape[1],device="cuda")).inverse()@self.w.T
        self.invert=gpu(np.cumsum(mask)-1,torch.long)
        self.rest=gpu(q)
        seq=PixelCentre(discover(ASSETS)[src.name])
        basis=np.stack([seq.orbit.basis(i,30) for i in range(32)])
        self.s=238
        centre=np.array(seq.orbit.anchor)+(basis@np.array([0.,-65.,94.]))[:,:2]
        offset=np.array(seq.orbit.anchor)-np.rint(centre)+self.s//2
        self.cams=gpu(np.concatenate([basis,np.column_stack([offset,np.zeros(32)])[:,:,None]],axis=2))
        self.others=gpu(f[(~cells)&(tag[f[:,0]]=="Horse")],torch.int32)

    def exposed(self,d):
        # Surfaces behind the frame must also be correct when the cart is hidden.
        # Preserve the whole horse silhouette with a guard band along any changed pixel.
        now=self.pose(d)
        bad=torch.zeros(self.n,device="cuda",dtype=torch.bool)
        total=0
        for t in range(0,45,5):
            block=slice(t,t+5)
            raw=self.rest[block]
            q0=self.orig[block].contiguous()
            q1=now[block].contiguous()
            _,fixed=project(self.k,raw,self.others,self.cams,self.s)
            p0,z0=project(self.k,q0,self.faces,self.cams,self.s)
            p1,z1=project(self.k,q1,self.faces,self.cams,self.s)
            diff=((z0!=0)^(z1!=0))&(fixed==0)
            total+=int(diff.sum())
            if not diff.any():continue
            tags=torch.zeros((len(raw),self.n),device=z0.device,dtype=torch.int32)
            dummy=torch.zeros_like(z0,dtype=torch.float32)
            for projected,covered,other in ((p0,z0,z1),(p1,z1,z0)):
                self.k.call("coverage_changes",len(self.faces),32,len(raw),projected,
                            self.faces,covered*diff,other,dummy,tags,self.n,len(self.faces),self.s,0)
            bad|=tags.any(0).bool()
        return total,bad


def bend(x,edges):
    i,j,k,l=edges.T
    along=x[:,j]-x[:,i]
    left=torch.nn.functional.normalize(torch.linalg.cross(along,x[:,k]-x[:,i]),dim=2)
    right=torch.nn.functional.normalize(torch.linalg.cross(x[:,l]-x[:,i],along),dim=2)
    return 1.-(left*right).sum(2).clamp(-1.,1.)


def stats(a,d):
    e=a.edges.long()
    f=a.faces.long()
    p=a.pose(d)
    old=torch.cat([a.prev,a.orig])
    r,l=triangle_ratios(old,torch.cat([a.prev+d,p]),f,e[:,:2])
    q=p-a.orig
    acc=(q.roll(-1,0)+q.roll(1,0)-2*q).norm(dim=2)
    curve=bend(p,e)
    return dict(angle=float(torch.rad2deg(torch.acos(1.-curve)).mean()),
                sharp=int((curve>1.).sum()),energy=float(curve.mean()),
                peak=float(q.norm(dim=2).max()),acc=float(acc.max()),area=float(r.min()),
                short=float(l.min()),long=float(l.max()))


def loss(a,d):
    # Penalize turns across actual shared edges. A weighted squared distance
    # to the current stride limits shrinking and preserves the flank volume.
    e=a.edges.long()
    q=a.pose(d)
    bend_cost=bend(q,e).sum()
    penalty=.38*(d*d).sum()*len(q)/len(d)
    temporal=(d.roll(1,0)+d.roll(-1,0)-2*d)
    return bend_cost+penalty+.44*temporal.square().sum()


def solve(a,live,budget,steps=94):
    d=torch.zeros_like(a.prev,requires_grad=True)
    opt=torch.optim.Adam([d],lr=.04)
    for it in range(steps):
        opt.zero_grad()
        opt.param_groups[0]["lr"]=.046*(1.-it/steps)**1.11+.002
        value=loss(a,d)
        value.backward()
        opt.step()
        with torch.no_grad():
            d.copy_(repair(a,bound(d,budget),live,budget,3))
            if it%23==0:print("turn",it,stats(a,d),flush=True)
    return d.detach()


def stabilize(a,d,live,budget):
    for _ in range(16):
        d=repair(a,bound(d,budget),live,budget,32)
        bad=a.contacts(d)
        if bad is None:break
        budget[:,bad]=0.
        live[bad]=0
    else:raise ValueError("Check local intersections")
    d,budget=secure(a,d,live,budget,initial=80)
    for _ in range(15):
        total,at=a.exposed(d)
        print("outline",total,int(at.sum()),flush=True)
        if not total:return d,budget
        budget*=soften(a.faces.long(),at,2)[None,:,None]
        live[at]=0
        d,budget=secure(a,bound(d,budget),live,budget,initial=58)
    raise ValueError("Check silhouette")


def run(k,src,dest):
    checked(src,"result.json")
    pack,f,tag,sk=read(src)
    a=Patch(k,src,pack,f,tag,sk)
    before=stats(a,torch.zeros_like(a.prev))
    print(src.name,len(a.v),before,flush=True)
    radius=gpu(a.strength[a.mask])
    live=(radius>.001).int()
    budget=1.5*radius[None,:,None]*live[None,:,None]
    d=solve(a,live,budget)
    for _ in range(8):
        d,budget=stabilize(a,d,live,budget)
        after=stats(a,d)
        print(src.name,after,flush=True)
        new=pack["points"].copy()
        new[:,a.mask]=a.pose(d).cpu().numpy()
        shape=pack["shape"].copy()
        shape[:,a.mask]+=d.cpu().numpy()
        changed=dict(pack,shape=shape,points=new)
        proof,bad=prove(k,changed,f,sk,.015)
        if bad is None:break
        affected=bad[a.mask[bad]]
        if not len(affected):raise ValueError("Check intersection outside flanks")
        lock=a.invert[gpu(affected,torch.long)]
        budget[:,lock]=0.
        live[lock]=0
    else:raise ValueError("Persistent contact")
    if (after["angle"]>=before["angle"] or after["energy"]>=before["energy"] or after["acc"]>.64
            or after["area"]<.495 or after["short"]<.74 or after["long"]>1.26):
        raise ValueError("Check smoothness")
    keep=a.strength==0.
    if not np.array_equal(pack["shape"][:,keep],shape[:,keep]):raise ValueError("Unexpected change")
    dest.mkdir(exist_ok=False,parents=True)
    for name in ("skin.npz","surface.npz","standing.npz"):copyfile(src/name,dest/name)
    np.savez(dest/"correction.npz",**changed)
    save(dest/"result.json",dict(parent=src.parent.name,source=sha(src/"result.json"),proof=proof,horse=True,
         before=before,after=after,active=int((d.norm(dim=2).amax(0)>.0001).sum()),
         files={p.name:sha(p) for p in dest.iterdir()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("dest")
    parser.add_argument("names",nargs="+",choices=["chariot","chariot_archer"])
    args=parser.parse_args()
    light()
    k=Kernels()
    for unit in args.names:run(k,output_folder(args.source,unit),output_folder(args.dest,unit))