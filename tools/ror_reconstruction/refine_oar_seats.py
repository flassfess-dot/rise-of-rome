"""Fit the inboard length of each shaft against the reconstructed side."""
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from refine_contours import gpu


def interpolate(a,b,steps):
    """Match the parent-relative, cyclic glTF interpolation."""
    t,n=a.shape[:2]
    offset=b.transpose(0,1,3,2)@np.roll(b,-1,axis=0)
    axis=Rotation.from_matrix(offset.reshape(-1,3,3)).as_rotvec().reshape(t,n,3)
    u=np.arange(steps)[None,:,None,None]/steps
    rotation=Rotation.from_rotvec((axis[:,None]*u).reshape(-1,3)).as_matrix()
    r=b[:,None]@rotation.reshape(t,steps,n,3,3)
    p=a[:,None]*(1-u)+np.roll(a,-1,axis=0)[:,None]*u
    return p.reshape(-1,n,3),r.reshape(-1,n,3,3)


def bounds(allowed,margin):
    """Longer extensions approach the hull. Limit the whole interval at once."""
    u=np.arange(allowed.shape[1])[None,:,None]/allowed.shape[1]
    def trajectory(x):
        return x[:,None]*(1-u)+np.roll(x,-1,axis=0)[:,None]*u
    limit=allowed-margin
    solution=limit[:,0].copy()
    excess=(trajectory(solution)-limit).max(1)
    solution-=np.maximum(excess,np.roll(excess,1,axis=0))
    return solution,allowed-trajectory(solution)


@torch.no_grad()
def strike(tri,origin,direction):
    # All queries for one oar, in the rigid hull frame. Return the nearest
    # surface along the inward axis across the root cross section.
    p,q,r=gpu(tri).unbind(1)
    e,f=q-p,r-p
    n=torch.linalg.cross(e,f)
    out=[]
    chunk=max(1,900000//(len(p)*origin.shape[1]))
    for i in range(0,len(direction),chunk):
        d=gpu(direction[i:i+chunk])[:,None]
        o=gpu(origin[i:i+chunk])
        det=-(n*d).sum(-1)
        vec=o[:,:,None]-p
        u=(vec*torch.linalg.cross(d,f[None])[:,None]).sum(-1)/det[:,None]
        v=(vec*torch.linalg.cross(e[None],d)[:,None]).sum(-1)/det[:,None]
        h=(vec*n).sum(-1)/det[:,None]
        visible=(det.abs()[:,None]>1.e-7)&(u>=-1.e-6)&(v>=-1.e-6)&(u+v<=1.000001)&(h>=0.)
        out.append(h.masked_fill(~visible,1.e6).amin((1,2)))
    return torch.cat(out).cpu().numpy()


def seating(body,hull,change,poses,sample,steps=16,margin=.21):
    r,tr=hull[:,:,:3],hull[:,:,3]
    base,orient=poses[:2]
    a=(base-tr[:,None])@r
    b=r[:,None].transpose(0,1,3,2)@orient
    p,q=interpolate(a,b,steps)
    tri=(np.asarray(body.vertices)+change)[body.faces]
    low,high=tri.min(1),tri.max(1)
    cross=sample[:10,1:3]
    halfway=(cross+np.roll(cross,1,axis=0))/2
    rings=np.vstack([cross,halfway,cross*.65,cross*.32,np.zeros((1,2))])
    hits=[]
    for j in range(p.shape[1]):
        d=q[:,j,:,0]
        origin=p[:,j,None]+rings@q[:,j,:,1:].transpose(0,2,1)+d[:,None]*4
        reach=p[:,j]-d*26
        lo=np.minimum(origin.min((0,1)),reach.min(0))-3.
        hi=np.maximum(origin.max((0,1)),reach.max(0))+3.
        candidates=(low<=hi).all(1)&(high>=lo).all(1)
        hits.append(strike(tri[candidates],origin,-d)-4)
    allowed=np.stack(hits,1).reshape(len(base),steps,-1)
    if not np.all(np.isfinite(allowed)) or allowed.max()>25:raise ValueError("Seat outside the hull")
    ports,space=bounds(allowed,margin)
    if np.min(ports+poses[2]*sample[10,0])<.15:raise ValueError("Too short at the oarlock")
    return ports,space