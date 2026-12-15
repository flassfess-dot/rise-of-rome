"""Resolve isolated subframe contacts by projecting onto candidate separating planes."""
import numpy as np
import torch

from refine_contact import detect
from refine_contours import Kernels,gpu,edge_faces
from refine_subframe import affine
from refine_guard_correct import triangle_ratios


def projections(triangles,linear,margin=.012):
    """Minimum squared shifts for a set of separating planes under the skin matrices."""
    if margin<=0:raise ValueError("Expected a positive gap")
    pts=triangles.reshape(2,3,3)
    edges=np.roll(pts,1,axis=1)-pts
    axes=np.vstack([np.cross(edges[:,0],edges[:,1]),np.cross(edges[0,:,None],edges[1,None]).reshape(-1,3)])
    axes=axes[np.linalg.norm(axes,axis=1)>1.e-8]
    axes/=np.linalg.norm(axes,axis=1,keepdims=True)
    axes=np.vstack([axes,-axes])
    distance=axes@triangles.T
    gap=distance[:,:3].min(1)-distance[:,3:].max(1)
    if gap.max()>0:raise ValueError("The reported pair is already separated")
    direction=np.einsum("ni,vij->nvj",axes,linear)
    length2=(direction**2).sum(2).clip(1.e-12)
    start=distance[:,:3].min(1)-.5*margin
    u=np.linspace(0.,1.,17)[None,:,None]
    plane=start[:,None,None]+(margin-gap)[:,None,None]*u
    sign=np.array([1.,1.,1.,-1.,-1.,-1.])
    shift=np.maximum((plane-distance[:,None])*sign+.5*margin,0.)*sign
    delta=direction[:,None]*(shift/length2[:,None])[:,:,:,None]
    delta=delta.reshape(-1,6,3)
    return delta[np.argsort((delta**2).sum((1,2)))]


@torch.no_grad()
def separate(mesh,skin,tick,maximum=.33,margin=.012):
    k=Kernels()
    field=affine(skin,16)
    v=gpu(mesh.vertices)
    field=torch.cat([field,torch.eye(3,4,device=v.device).expand(1,len(v),3,4)])
    base=(field[...,:3]@v[None,:,:,None])[...,0]+field[...,3]
    f=gpu(mesh.faces,torch.int32)
    pairs=detect(k,base.contiguous(),f)
    if len(pairs)!=1:raise ValueError("Expected one isolated contact")
    t,i,j=pairs[0]
    ids=f[torch.stack([i,j])].long().flatten()
    linear=field[:,ids,:,:3]
    ds=projections(base[t,ids].cpu().numpy(),linear[t].cpu().numpy(),margin)
    faces=f.long()
    edges=gpu(edge_faces(mesh.faces)[:,:2],torch.long)
    local_faces=faces[torch.isin(faces,ids).any(1)]
    local_edges=edges[torch.isin(edges,ids).any(1)]
    tests=0
    best=None
    tick(("contact",int(t),int(i),int(j),ids.tolist(),float(np.linalg.norm(ds[0],axis=1).max())))
    for d in ds:
        if np.linalg.norm(d,axis=1).max()>maximum:continue
        candidate=base.clone()
        candidate[:,ids]+=(linear@gpu(d)[None,:,:,None])[...,0]
        area,length=triangle_ratios(base,candidate,local_faces,local_edges)
        if area.min()<.43 or length.min()<.70 or length.max()>1.30:continue
        change=float((base[:,:,2].amin(1)-candidate[:,:,2].amin(1)).abs().max())
        if change>.30:continue
        checks=detect(k,candidate.contiguous(),f)
        tests+=1
        if not len(checks):
            best=d
            break
    if best is None:raise ValueError(f"No safe displacement across {tests} candidates")
    out=mesh.copy()
    out.vertices[ids.cpu().numpy()]+=best
    if not out.is_volume:raise ValueError("Edited surface is invalid")
    record=dict(indices=ids.tolist(),substep=int(t),tests=tests,margin=margin,samples=len(field)-1,
                displacement=best.tolist(),maximum_px=float(np.linalg.norm(best,axis=1).max()),
                area_min=float(area.min()),edge_min=float(length.min()),edge_max=float(length.max()),support_px=change)
    tick(record)
    return out,record
