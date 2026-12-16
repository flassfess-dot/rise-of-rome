"""Condense the 45 occlusion masks into evidence for a rigid assembly in 32 projections."""
from dataclasses import dataclass
import json
import os

import numpy as np
import torch

from night_worker import sha,throttle
from refine_contours import Kernels,distance_images,edge_faces,gpu
from refine_source import ASSETS,PixelCentre,discover,output_folder
from refine_suite import verified

FIXTURES=("Body","Rail","Upright","Trim","Frame")


def count_pixels(truth,frozen):
    """Fixed union and intersection, plus the possible gain and cost of covering each remaining pixel."""
    return ((truth&frozen).sum((-2,-1)),(truth|frozen).sum((-2,-1)),
            (truth&~frozen).sum(0),(~truth&~frozen).sum(0))


def compact(v,f,select):
    if np.any(select[f]!=select[f[:,:1]]):raise ValueError("Shared face across objects")
    indices=np.where(select)[0]
    return v[...,indices,:],np.searchsorted(indices,f[select[f[:,0]]])


def project(k,v,f,cameras,size):
    t,n,_=v.shape
    d=len(cameras)
    points=torch.empty((t,d,n,3),device=v.device)
    z=torch.zeros((t,d,size,size),device=v.device,dtype=torch.int32)
    k.call("project",n,d,t,v,cameras,points,n)
    k.call("depth",len(f),d,t,points,f,z,n,len(f),size)
    return points,z


def extract(src,dest,seq,k):
    if not verified(src):raise ValueError("Unverified rig")
    source=sha(src/"walk.glb")
    with np.load(src/"standing.npz") as parts, np.load(src/"correction.npz") as data:
        tags=parts["roles"]
        v=data["base"]
        poses=data["points"]
        if np.max(np.abs(poses[:,np.isin(tags,FIXTURES)]-v[np.isin(tags,FIXTURES)]))>=.001:
            raise ValueError("Rigid projection needs stationary hardware")
    f=np.load(src/"surface.npz")["f"]
    moving=np.isin(tags,FIXTURES)
    fixed,tri=compact(poses,f,~moving)
    pieces,F=compact(v,f,moving)
    o=seq.orbit
    size=o.canvas_size
    cams=np.stack([np.column_stack([o.basis(d,30),[*o.anchor,0]]) for d in range(32)])
    cameras=gpu(cams)
    mesh=gpu(tri,torch.int32)
    _,z=project(k,gpu(pieces)[None],gpu(F,torch.int32),cameras,size)
    furnished=z!=0
    before=np.asarray(json.loads((src/"scores.json").read_bytes())["values"])[:,:,1,0].T
    if seq.period!=45 or before.shape!=(45,32):raise ValueError("Unexpected cycle")
    n=np.zeros((32,size,size),np.int16)
    cost=n.copy()
    scores=[]
    occupied=[]
    empty=[]
    for p in range(0,seq.period,5):
        _,buf=project(k,gpu(fixed[p:p+5]),mesh,cameras,size)
        frozen=buf!=0
        reference=np.stack([[np.asarray(seq.frame(d,t).getchannel("A"))>127 for d in range(32)] for t in range(p,p+5)])
        truth=gpu(reference,torch.bool)
        hit,union,g,c=count_pixels(truth,frozen)
        n+=g.cpu().numpy().astype(np.int16)
        cost+=c.cpu().numpy().astype(np.int16)
        occupied.append(hit.cpu().numpy())
        empty.append(union.cpu().numpy())
        current=frozen|furnished
        scores.append(((current&truth).sum((-2,-1))/(current|truth).sum((-2,-1))).cpu().numpy())
    scores=np.vstack(scores)
    err=np.max(abs(before-scores))
    if err>.0009:raise ValueError(f"Native replay mismatch {err}")
    dest.mkdir(parents=True,exist_ok=True)
    data=dict(cams=cams,gain=n.astype(np.uint8),cost=cost.astype(np.uint8),hit=np.vstack(occupied),union=np.vstack(empty),
              source=source,mask=sha(src/"standing.npz"),positions=sha(src/"correction.npz"),base=scores)
    np.savez(dest/"evidence.npz",**data)
    a=int(data["hit"].sum())
    b=int(data["union"].sum())
    optimum=max((a+int(n[n>m*cost].sum()))/(b+int(cost[n>m*cost].sum())) for m in [.75,.88,.92,.95,.98,1.])
    print(src.name,"base",scores.mean(),"replay",err,"independent pixel estimate",round(optimum,5),flush=True)


@dataclass
class Evidence:
    k:object
    cams:object
    size:int
    target:object
    fixed:object
    gain:object
    cost:object
    intersection:object
    union:object

    @classmethod
    def load(cls,src,folder,k):
        with np.load(folder/"evidence.npz") as data:
            for file,key in [("walk.glb","source"),("standing.npz","mask"),("correction.npz","positions")]:
                if sha(src/file)!=str(data[key]):raise ValueError("Stale evidence")
            n,c=data["gain"].astype(float),data["cost"].astype(float)
            free=n+c
            # A location hidden for the entire walk is neutral. It cannot require a new face.
            target=np.where(free==0,True,n>.94*c)
            distance=torch.empty(n.shape,device="cuda")
            distance_images(k,np.asarray(target,np.uint8)*255,distance)
            return cls(k,gpu(data["cams"]),n.shape[1],distance,gpu(free==0,torch.bool),gpu(n),gpu(c),
                       gpu(data["hit"].sum(axis=0)),gpu(data["union"].sum(axis=0)))

    def measure(self,points,faces,edges=None,limit=4.,fine=0.):
        n=len(points)
        d=len(self.cams)
        uv,z=project(self.k,points[None].contiguous(),faces,self.cams,self.size)
        visible=z[0]!=0
        hit=self.intersection+(visible*self.gain).sum((1,2))
        union=self.union+(visible*self.cost).sum((1,2))
        if edges is None:return hit/union
        z[0].masked_fill_(self.fixed,0x45800000)
        grad=torch.zeros_like(points)
        self.k.call("contour",len(edges),d,1,uv,edges,self.cams,z,self.target,grad,n,len(edges),
                    self.size,float(limit),float(fine))
        return grad/d,hit/union


def light():
    original=os.environ.get("CUDA_VISIBLE_DEVICES")
    throttle(2)
    if original is None:os.environ.pop("CUDA_VISIBLE_DEVICES",None)
    else:os.environ["CUDA_VISIBLE_DEVICES"]=original
    torch.set_num_threads(1)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("version")
    parser.add_argument("cache")
    parser.add_argument("names",nargs="+")
    args=parser.parse_args()
    light()
    units=discover(ASSETS)
    k=Kernels()
    for name in args.names:
        extract(output_folder(args.version,name),output_folder(args.cache,name),PixelCentre(units[name]),k)
        torch.cuda.empty_cache()