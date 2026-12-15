"""Preserve a moving component by changing its bind orientation and clearing rest pairs."""
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from refine_contact import detect
from refine_contours import Kernels,edge_faces,gpu
from refine_guard_correct import triangle_ratios
from refine_isolated import projections
from refine_rebind import local_masks,neighbourhood
from refine_resurface import shell_support
from refine_rolling import pieces
from refine_subframe import affine


def turns(pts):
    """Rigid turns about successive pivots along the principal axis of the component."""
    center=pts.mean(0)
    axis=np.linalg.svd(pts-center,full_matrices=False)[2][0]
    if axis[abs(axis).argmax()]<0:axis=-axis
    basis=np.eye(3)[2 if abs(axis[2])<.95 else 1]
    first=np.cross(axis,basis)
    first/=np.linalg.norm(first)
    second=np.cross(axis,first)
    for t in (0,-1.,1.,-2.,2.,-3.,3.,-5.,5.):
        pivot=center+axis*t
        length=np.linalg.norm(pts-pivot,axis=1).max()
        for angle in np.linspace(0,2*np.pi,34,endpoint=False):
            direction=np.cos(angle)*second+np.sin(angle)*first
            for radius in (.95,1.12,1.33,1.58,1.75,1.9,2.1,2.25):
                value=direction*radius/length
                if np.linalg.norm(value)>.24:continue
                rot=Rotation.from_rotvec(value).as_matrix()
                delta=(pts-pivot)@(rot-np.eye(3)).T
                yield delta,pivot,value


def ratios(base,trial,mesh,ids):
    f=gpu(mesh.faces,torch.long)
    e=gpu(edge_faces(mesh.faces)[:,:2],torch.long)
    f=f[torch.isin(f,ids).any(1)]
    e=e[torch.isin(e,ids).any(1)]
    ar,lr=triangle_ratios(base,trial,f,e)
    return dict(area_min=float(ar.min()),edge_min=float(lr.min()),edge_max=float(lr.max()))


def separate_rest(mesh,xyz,field,faces,rest):
    """Project independent pairs onto separating planes and retain the original winding."""
    if not 0<len(rest)<=4:raise ValueError("Requires a few disjoint rest contacts")
    changed=mesh.copy()
    indices=[]
    for _,i,j in rest:
        ids=mesh.faces[[i,j]].flatten()
        if np.intersect1d(ids,indices).size:raise ValueError("Overlapping rest pairs")
        identity=np.broadcast_to(np.eye(3),(6,3,3))
        delta=projections(gpu(mesh.vertices[ids]).cpu().numpy(),identity,.015)[0]
        if np.linalg.norm(delta,axis=1).max()>.15:raise ValueError("Rest adjustment too large")
        changed.vertices[ids]+=delta
        indices.extend(ids)
    v=gpu(changed.vertices)
    posed=((field[...,:3]@v[None,:,:,None])[...,0]+field[...,3]).contiguous()
    ids=gpu(indices,torch.long)
    stats=ratios(torch.cat([xyz,gpu(mesh.vertices)[None]]),torch.cat([posed,v[None]]),mesh,ids)
    if stats["area_min"]<.43 or stats["edge_min"]<.70 or stats["edge_max"]>1.3:
        raise ValueError(f"Unstable rest patch {stats}")
    stats.update(maximum_px=float(np.linalg.norm(mesh.vertices-changed.vertices,axis=1).max()),
                 contacts=len(rest),indices=list(map(int,indices)))
    return changed,posed,stats


def subtree(skin,s):
    active=np.unique(skin.ids[s][skin.weights[s]>0])
    roots=[int(i) for i in active if skin.parents[i] not in active]
    if len(roots)!=1 or roots[0]==0:raise ValueError("No unique local root")
    if any(p in active and i not in active for i,p in enumerate(skin.parents)):
        raise ValueError("Shared child")
    affected=(np.isin(skin.ids,active)&(skin.weights>0)).any(1)
    if not np.array_equal(np.where(affected)[0],np.sort(s)):raise ValueError("Shared skin")
    return roots[0],active


def restore_translation(k,near,part,faces,orig,diff,compare,skin,s,support,mesh,angle,seq):
    from dataclasses import replace
    from refine_rebind import direction_set,displacement,smoothness,influence
    from refine_resurface import Anchors
    from refine_subframe import subposes
    joint,active=subtree(skin,s)
    parent=skin.parents[joint]
    n=len(skin.pos)
    anchor=Anchors(seq,angle,support["pins"])
    keep=np.isin(mesh.faces[:,0],s)
    index=np.full(len(mesh.vertices),-1)
    index[s]=np.arange(len(s))
    detail=gpu(index[mesh.faces[keep]],torch.int32)
    pos=orig+diff
    anchor.prepare(pos[::16],detail)
    dist=anchor.distance(pos[::16])
    lost=anchor.t[dist>=0.].cpu().numpy()
    if not len(lost):return skin,torch.zeros_like(diff),dict(joint=joint,local_delta=np.zeros((n,3)).tolist(),maximum_px=0.,acceleration_px=0.)
    rotations=gpu(subposes(skin,16)[0][:,parent])
    dirs=gpu(direction_set(80))
    best=None
    for width in (2.,2.7,3.8):
        influence_curve=gpu(influence(n,lost,width))
        for level in (.36,.46,.54,.62,.75,.88,.98):
            for vec in dirs:
                local=vec*level*influence_curve[:,None]
                step=displacement(local,rotations)
                speed=smoothness(step[::16])
                if speed>.65:continue
                if float(anchor.distance(pos[::16]+step[::16,None]).max())>-.004:continue
                if len(detect(k,near.index_copy(1,part,pos+step[:,None]),faces)):continue
                loss,bg,removed=compare(diff[::16]+step[::16,None])
                if loss:continue
                score=int(bg.sum())-removed,level,speed
                if best is None or score<best[0]:best=score,local,step
    if not best:raise ValueError("No uniform translation recovers the pins")
    (increase,level,accel),local,step=best
    changed=replace(skin,pos=skin.pos.copy())
    changed.pos[:,active]+=step[::16,None].cpu().numpy()
    track=dict(joint=joint,maximum_px=level,acceleration_px=accel,local_delta=local.cpu().tolist(),
               background_change=increase)
    return changed,step[:,None],track


@torch.no_grad()
def orient(seq,angle,mesh,skin,tick):
    k=Kernels()
    field=affine(skin,16)
    v=gpu(mesh.vertices)
    f=gpu(mesh.faces,torch.int32)
    xyz=((field[...,:3]@v[None,:,:,None])[...,0]+field[...,3]).contiguous()
    rest=detect(k,v[None].contiguous(),f).cpu().numpy()
    pairs=detect(k,xyz,f)
    if not len(pairs):raise ValueError("No crossing component")
    ids=mesh.faces[pairs[:,1:].cpu().numpy(),0]
    choices=[s for s in pieces(mesh)[1:] if len(s)<=64 and (np.isin(ids,s).sum(1)==1).all()
             and np.linalg.norm(np.ptp(mesh.vertices[s],axis=0))<=20.]
    if len(choices)!=1:raise ValueError("No unique small component")
    s=choices[0]
    index=gpu(s,torch.long)
    changed,posed,rest_info=separate_rest(mesh,xyz,field,f,rest)
    if np.intersect1d(rest_info["indices"],s).size:raise ValueError("Rest and motion overlap")
    if len(detect(k,gpu(changed.vertices)[None].contiguous(),f)):raise ValueError("Rest still crossed")
    tick(("rest",rest_info))
    matrix=field[:,index,:,:3].contiguous()
    del field
    support=shell_support(k,seq,angle,mesh,xyz[::16],s)
    compare=local_masks(k,seq,angle,mesh,xyz,s,width=32)
    near,faces,part=neighbourhood(posed,f,index,margin=3.3)
    orig=near[:,part]
    best=None
    passed=0
    for tested,(delta,pivot,rotation) in enumerate(turns(mesh.vertices[s]),1):
        diff=(matrix@gpu(delta)[None,:,:,None])[...,0]
        if len(detect(k,near.index_copy(1,part,orig+diff),faces)):continue
        loss,bg,removed=compare(diff[::16])
        passed+=1
        score=loss,int(bg.sum())-removed,float(np.linalg.norm(delta,axis=1).max())
        if best is None or score<best[0]:best=score,delta,pivot,rotation
    if not best:raise ValueError("No safe turn")
    score,delta,pivot,rotation=best
    changed.vertices[s]+=delta
    diff=(matrix@gpu(delta)[None,:,:,None])[...,0]
    skin,step,track=restore_translation(k,near,part,faces,orig,diff,compare,skin,s,support,mesh,angle,seq)
    support['track']=track
    tick(('translated',track['maximum_px'],track['acceleration_px']))
    moved=posed.index_copy(1,index,posed[:,index]+diff+step)
    if len(detect(k,torch.cat([moved,gpu(changed.vertices)[None]]),f)):raise ValueError("Residual crossing")
    orientation=dict(pivot=pivot.tolist(),rotation=rotation.tolist(),maximum_px=score[2],
                     translation={k:v for k,v in track.items() if k!="local_delta"},
                     tested=tested,passed=passed,initial_lost=score[0],background_change=score[1],
                     rest=rest_info,components=int(mesh.body_count),
                     **ratios(xyz,moved,mesh,index))
    tick(("turn",orientation))
    support.update(vertices=s.tolist(),joint=track['joint'],samples=len(xyz),contacts=len(pairs),
                   diameter_px=float(np.linalg.norm(np.ptp(mesh.vertices[s],axis=0))),turn=orientation)
    return changed,skin,support