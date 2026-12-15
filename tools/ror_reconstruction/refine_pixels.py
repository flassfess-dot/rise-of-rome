"""Selective updates of the existing 3D spline using the rasterized silhouette changes."""
import numpy as np
import torch

from refine_contours import Silhouettes,gpu
from refine_correct import schedule,poses
from refine_subframe import affine


def changed(model,before,after):
    k,n,d,s=model.k,model.n,model.views,model.s
    tags=torch.zeros((len(before),n),dtype=torch.int32,device=before.device)
    batch=max(1,24000000//(d*s*s))
    for j in range(0,len(before),batch):
        part=slice(j,j+batch)
        r=len(before[part])
        def project(p):
            x=torch.empty((r,d,n,3),device=before.device)
            z=torch.zeros((r,d,s,s),device=x.device,dtype=torch.int32)
            k.call("project",n,d,r,p[part],model.cams,x,n)
            k.call("depth",len(model.faces),d,r,x,model.faces,z,n,len(model.faces),s)
            return x,z
        a,old=project(before)
        b,new=project(after)
        for i,(uv,src,dst) in enumerate(((a,old,new),(b,new,old))):
            k.call("coverage_changes",len(model.faces),d,r,uv,model.faces,src,dst,
                   model.sdf[part],tags[part],n,len(model.faces),s,i)
        del a,b,old,new,uv,src,dst
    return tags


def select(w,tags):
    affected=(w.T>0.).float()
    gains=(affected@(tags==1).float())>0.
    losses=(affected@(tags>=2).float())>0.
    return gains&~losses


@torch.no_grad()
def relax(seq,m,sk,sh,maximum,tick,steps=248,cap=.235,locked=None):
    model=Silhouettes(seq,30,m)
    A=affine(sk,1).contiguous()
    v=gpu(m.vertices)
    B=(A[...,:3]@v[None,:,:,None])[...,0]+A[...,3]
    w=gpu(schedule(seq.period,len(sh)))
    start=gpu(sh)
    q=start.clone()
    limit=torch.maximum(q.norm(dim=2,keepdim=True),torch.as_tensor(maximum,device=q.device))
    proj=(w.T@w+.125*torch.eye(len(sh),device=q.device)).inverse()@w.T
    rng=torch.Generator(device=q.device).manual_seed(971)
    fixed=gpu(locked,torch.long) if locked is not None else None
    if fixed is not None and torch.any(start[:,fixed]!=0.):raise ValueError("Expected fixed vertices")
    best=None
    for step in range(steps+1):
        radius=[.014,.028,.05,.077,.035,.01,.004,.094,.133,.023,.049,.008][step%12]
        fine=3.98-radius*4.
        xyz=poses(A,B,w,q).contiguous()
        G,score=model.forces(xyz,limit=1.,fine=fine,per_view=True)
        mean=float(score.mean())
        worst=float(score.min())
        count=int((score>=.99).sum())
        if step%60==0 or step==steps:tick((step,mean,worst,count,float((q-start).norm(dim=2).max())))
        if best is None or mean>best[0]:best=mean,q.clone()
        if step==steps:break
        g=(A[...,:3].transpose(-1,-2)@G[...,None])[...,0]
        gpu_shape=g
        g=(proj@g.flatten(1)).reshape_as(q)
        drift=g/g.norm(dim=2,keepdim=True).clamp_min(.00025)
        if step%5==1:
            raw=(w.T@gpu_shape.flatten(1)).reshape_as(q)
            drift=raw/raw.norm(dim=2,keepdim=True).clamp_min(.00025)
        if step>=7:
            drift=drift+(.25+.12*(step%5))*torch.randn(q.shape,device=q.device,generator=rng)
        if step>=92 and step%4==0:radius*=1.50
        if step>steps*.84:radius*=.25
        trial=q-radius*drift
        delta=trial-start
        trial=start+delta*(cap/delta.norm(dim=-1,keepdim=True).clamp_min(.00001)).clamp_max(1.)
        trial*=torch.minimum(limit/trial.norm(dim=-1,keepdim=True).clamp_min(.001),torch.ones_like(limit))
        if fixed is not None:trial[:,fixed]=0.
        for _ in range(2):
            new=poses(A,B,w,trial).contiguous()
            tags=changed(model,xyz,new)
            keep=select(w,tags)
            trial=torch.where(keep[:,:,None],trial,q)
        q=trial
    return best[1].cpu().numpy()