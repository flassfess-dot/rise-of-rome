"""Ease a local surface control during contact and verify the adjoining fold."""
from collections import Counter
from dataclasses import replace
import numpy as np
import torch

from refine_contact import detect
from refine_contours import Kernels,gpu
from refine_islands import subset
from refine_rebind import influence,displacement,smoothness,isolated_leaf
from refine_resurface import shell_support
from refine_rolling import pieces
from refine_subframe import affine,subposes,repair
from refine_turn import ratios


def metrics(mesh,old,new,ids):
    """Report strain against the unposed edges, including previously crushed edges."""
    v=gpu(mesh.vertices)
    e=gpu(mesh.edges_unique,torch.long)
    e=e[torch.isin(e,ids).any(1)]
    f=gpu(mesh.faces,torch.long)
    f=f[torch.isin(f,ids).any(1)]
    reference=(v[e[:,0]]-v[e[:,1]]).norm(dim=1)
    def state(xyz):
        ratio=(xyz[:,e[:,0]]-xyz[:,e[:,1]]).norm(dim=2)/reference
        i,j,k=xyz[:,f].unbind(2)
        n=torch.linalg.cross(j-i,k-i)
        return dict(compression=float(ratio.min()),stretch=float(ratio.max()),
                    strain=float(torch.log(ratio).square().mean()),
                    reversals=int(((n*n.roll(-1,0)).sum(-1)<=0.).sum()))
    return dict(before=state(old),after=state(new),**ratios(old,new,mesh,ids))


def curve(skin,params,times):
    joint=int(params[0])
    direction=np.array(params[1:],dtype=float)
    length=np.linalg.norm(direction)
    if (len(params)!=4 or joint!=params[0] or joint<=0 or joint>=len(skin.names)
            or not skin.names[joint].startswith("Surface.Patch.") or joint in skin.parents
            or not 0<length<=3.5):raise ValueError("Expected an isolated surface control and a bounded offset")
    n=len(skin.pos)
    bins=Counter(times//16)
    core=np.asarray([t for t in times if bins[t//16]>=5])
    if not len(core):raise ValueError("No extended fold")
    amplitude=influence(n,core/16.,width=max(3.2,3.2*np.sqrt(length)))
    local=gpu(amplitude[:,None]*direction)
    rotation=gpu(subposes(skin,16)[0][:,skin.parents[joint]])
    step=displacement(local,rotation)
    acceleration=smoothness(step[::16])
    if acceleration>.65:raise ValueError("Abrupt transition")
    rig=replace(skin,pos=skin.pos.copy())
    rig.pos[:,joint]+=step[::16].cpu().numpy()
    return rig,dict(joint=joint,maximum_px=float(length),acceleration_px=acceleration,
                    local_delta=local.cpu().tolist())


def replay(v,skin):
    field=affine(skin,16)
    return ((field[...,:3]@v[None,:,:,None])[...,0]+field[...,3]).contiguous()


def ease(seq,angle,mesh,skin,tick,params,diagonals=None):
    k=Kernels()
    parts=pieces(mesh)
    if len(parts)!=2 or len(parts[1])>8:raise ValueError("Requires one tiny detached shell")
    s=parts[1]
    diameter=float(np.linalg.norm(np.ptp(mesh.vertices[s],axis=0)))
    if diameter>4.:raise ValueError("Too large")
    joint=isolated_leaf(skin,s)
    v=gpu(mesh.vertices)
    f=gpu(mesh.faces,torch.int32)
    if len(detect(k,v[None].contiguous(),f)):raise ValueError("Rest surface is not clean")
    xyz=replay(v,skin)
    pairs=detect(k,xyz,f)
    support=shell_support(k,seq,angle,mesh,xyz[::16],s)
    count=int(np.isin(mesh.faces[pairs[:,1:].cpu().numpy(),0],s).any(1).sum())
    if not (0<count<len(pairs) and len(support["pins"])<=5 and
            support["background"]>=max(1,8*len(support["pins"])) and
            len(support["visible"])<=seq.period*32):raise ValueError("Not a weak intersecting shell")
    support.update(vertices=s.tolist(),joint=joint,samples=len(xyz),contacts=count,diameter_px=diameter)
    base,rig=subset(mesh,skin,[s])
    keep=~np.isin(np.arange(len(v)),s)
    old=xyz[:,keep].contiguous()
    del xyz
    faces=gpu(base.faces,torch.int32)
    crossings=detect(k,old,faces)
    rig,track=curve(rig,params,np.unique(crossings[:,0].cpu().numpy()))
    if diagonals:
        from refine_relax import retriangulate,balance
        base,swaps=retriangulate(base,diagonals)
        faces=gpu(base.faces,torch.int32)
        rig,weights=balance(k,base,rig,track["joint"],old,replay(gpu(base.vertices),rig),tick)
        track.update(swaps=swaps,balance=weights)
        fixed,history=base,[]
    else:
        fixed,history=repair(base,rig,tick,iterations=96,include_rest=True,substeps=16)
    new=replay(gpu(fixed.vertices),rig)
    if len(detect(k,torch.cat([new,gpu(fixed.vertices)[None]]),faces)):
        raise ValueError("Remaining contact")
    delta=(old-new).norm(dim=2).amax(0)
    active=torch.where(delta>.0005)[0]
    if not 0<len(active)<.075*len(base.vertices):raise ValueError("Not a local adjustment")
    report=metrics(base,old,new,active)
    report.update(affected=len(active),body_vertices=len(base.vertices),
                  moved_px=float(delta.max()),contacts=len(crossings),rounds=len(history),
                  rest_px=float(np.linalg.norm(fixed.vertices-base.vertices,axis=1).max()),
                  **{k:v for k,v in track.items() if k!="local_delta"})
    tick(("fold",report))
    before,after=report["before"],report["after"]
    if (after["reversals"] or after["strain"]>before["strain"] or
            after["stretch"]>before["stretch"] or after["compression"]<before["compression"]
            or report["rest_px"]>.22 or report["area_min"]<.43):
        raise ValueError("Fold quality degraded")
    support.update(fold=report,track=track)
    return base,fixed,rig,support