"""Refit the plume and muzzle in a moving assembly, preserving every other trajectory."""
import argparse
from shutil import copyfile

import numpy as np
import torch

from night_worker import save,sha
from refine_action_bundle import checked
from refine_cart_views import Kernels,light,gpu,project
from refine_contours import distance_images,edge_faces
from refine_passenger_fit import Passenger,check,prove,refine,focus,secure,smooth_time
from refine_rim_fit import read
from refine_source import output_folder,discover,ASSETS,PixelCentre
from refine_steed_join import speed
from refine_subframe import affine


class Forehead(Passenger):
    def __init__(self,k,src,pack,f,tag,sk,original):
        seq=PixelCentre(discover(ASSETS)[src.name])
        self.k=k
        self.s=size=156
        basis=np.stack([seq.orbit.basis(i,30) for i in range(32)])
        center=np.array(seq.orbit.anchor)+(basis@np.array([0.,-202.,132.]))[:,:2]
        lo=np.rint(center).astype(int)-size//2
        offset=np.array(seq.orbit.anchor)-lo
        self.cams=gpu(np.concatenate([basis,np.column_stack([offset,np.zeros(32)])[:,:,None]],axis=2))
        x=pack["base"]
        q=pack["points"]
        horse=tag=="Horse"
        distance=np.linalg.norm(q[0]-[0.,-204.,137.],axis=1)
        close=horse&(distance<53.)
        self.strength=np.clip((52.-distance)/12.,0.,1.)*close
        region=close[f].any(1)
        selected=np.unique(f[region])
        self.mask=mask=np.isin(np.arange(len(x)),selected)
        self.n=len(selected)
        self.locked=torch.zeros(self.n,device='cuda',dtype=torch.bool)
        self.v=gpu(x[mask])
        self.orig=gpu(q[:,mask])
        self.rot=affine(sk,1)[:,mask,:,:3].contiguous()
        self.prev=gpu(pack["shape"][:,mask])+self.v
        self.faces=gpu(np.searchsorted(selected,f[region]),torch.int32)
        edges=edge_faces(f[horse[f[:,0]]])
        self.edges=gpu(np.searchsorted(selected,edges[close[edges[:,:2]].any(1)]),torch.int32)
        self.w=gpu(pack["weights"])
        self.proj=(self.w.T@self.w+.08*torch.eye(self.w.shape[1],device="cuda")).inverse()@self.w.T
        self.fixed=torch.empty((45,32,size,size),device="cuda",dtype=torch.int32)
        self.sdf=torch.empty_like(self.fixed,dtype=torch.float32)
        self.input=gpu(np.concatenate([x[None],q]))
        self.invert=gpu(np.cumsum(mask)-1,torch.long)
        old,faces,*_=original
        self.ref=torch.empty((45,32),device="cuda")
        self.union=torch.empty_like(self.ref)
        prior=gpu(old["points"])
        before=gpu(faces,torch.int32)
        fixed=gpu(f[~region],torch.int32)
        for t in range(45):
            _,z=project(k,self.input[t+1:t+2],fixed,self.cams,size)
            self.fixed[t]=z[0]
            alpha=np.stack([np.asarray(seq.frame(d,t).getchannel("A").crop((u,v,u+size,v+size))) for d,(u,v) in enumerate(lo)])
            distance_images(k,alpha,self.sdf[t])
            _,z=project(k,prior[t:t+1],before,self.cams,size)
            self.ref[t]=((z[0]!=0)&(self.sdf[t]<0)).sum((1,2))
            self.union[t]=((z[0]!=0)|(self.sdf[t]<0)).sum((1,2))
        self.truth=self.sdf<0
        print(src.name,len(selected),check(self,torch.zeros_like(self.prev)),flush=True)

    def contacts(self,d):
        # Only faces around the moving region. Full sweep follows separately.
        from refine_contact import detect
        from refine_silhouette_basis import separating_margin
        points=self.pose(d)
        hits=detect(self.k,points,self.faces)
        if not len(hits):return None
        faces=self.faces[hits[:,1:]].long()
        pairs=points[hits[:,0,None,None],faces].cpu().numpy().astype(float)
        bad=faces[gpu(separating_margin(pairs[:,0],pairs[:,1])<.00001,torch.bool)].unique()
        if len(bad):
            # A very small slit between the feathers can close under a correction.
            # Retain the complete original trajectory of each affected vertex.
            self.locked[bad]=True
        return bad if len(bad) else None


def fit(k,src,dest):
    rec=checked(src,"result.json")
    parent=output_folder(rec["parent"],src.name)
    if sha(parent/"result.json")!=rec["source"]:raise ValueError("Check prior rig")
    pack,f,tag,sk=read(src)
    a=Forehead(k,src,pack,f,tag,sk,read(parent))
    strength=a.strength
    # Keep the new junction close to the already checked trajectory.
    strength[rec["tip"]]*=.36
    strength[np.unique(rec["bridge"])]*=.23
    strength=gpu(strength[a.mask])
    live=(strength>0).int()
    budget=1.6*strength[None,:,None]
    for _ in range(6):
        try:
            d=refine(a,torch.zeros_like(a.prev),live,budget,114)
            break
        except ValueError as exc:
            if str(exc)!="Check collisions and shape" or not a.locked.any():raise
            budget[:,a.locked]=0.
            live[a.locked]=0
    else:raise ValueError("Check local contour")
    budget[:,a.locked]=0.
    live[a.locked]=0
    d=focus(a,d,live,budget,70)
    for it in range(7):
        d,budget=secure(a,smooth_time(a,d,budget,20),live,budget,initial=60)
        result=check(a,d)
        print(src.name,result,flush=True)
        p=pack["points"].copy()
        p[:,a.mask]=a.pose(d).cpu().numpy()
        q=pack["shape"].copy()
        q[:,a.mask]+=d.cpu().numpy()
        changed=dict(pack,shape=q,points=p)
        proof,bad=prove(k,changed,f,sk,.015)
        if bad is None:break
        affected=bad[a.mask[bad]]
        if not len(affected):raise ValueError("Contact beyond selected region")
        budget[:,a.invert[gpu(affected,torch.long)]]=0.
    else:raise ValueError("Persistent contact")
    if result["gain"]<=0 or result["acc"]>.65 or result["area"]<.495:
        raise ValueError("Check contour refinement")
    after=speed(p,rec["tip"])
    print(src.name,after,flush=True)
    dest.mkdir(exist_ok=False,parents=True)
    for name in ("skin.npz","surface.npz","standing.npz"):copyfile(src/name,dest/name)
    np.savez(dest/"correction.npz",**changed)
    record=dict(rec,proof=proof,joined=sha(src/"result.json"),contour=result,after=after,
                files={p.name:sha(p) for p in dest.iterdir()})
    save(dest/"result.json",record)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("dest")
    parser.add_argument("names",nargs="+",choices=["chariot","chariot_archer"])
    args=parser.parse_args()
    light()
    k=Kernels()
    for unit in args.names:fit(k,output_folder(args.source,unit),output_folder(args.dest,unit))