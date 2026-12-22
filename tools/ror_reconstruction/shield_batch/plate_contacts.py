"""Intersection tests at the Blender tolerance in metres."""
import numpy as np
from refine_contact import detect
from refine_contours import Kernels,gpu
import torch

def straddle(a,b):
    n=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])
    d=np.einsum("ijk,ik->ij",b-a[:,:1],n)
    eps=1.e-6*np.linalg.norm(n,axis=1)
    return (d.min(1)<-eps)&(d.max(1)>eps)

def hits(model,q,faces,samples=1):
    f=gpu(faces,torch.int32)
    pos=gpu(q/.011)
    real=[]
    for i in range(samples):
        x=pos.lerp(pos.roll(-1,0),i/samples) if i else pos
        hit=detect(model,x.contiguous(),f)
        if len(hit):
            triangles=x[hit[:,0,None,None],f[hit[:,1:]].long()].cpu().numpy()*.011
            a,b=triangles.transpose(1,0,2,3)
            hit=hit[gpu(straddle(a,b)&straddle(b,a),torch.bool)]
            hit[:,0]=hit[:,0]*samples+i
            real.append(hit.cpu().numpy())
    return np.vstack(real) if real else np.empty((0,3),int)
