"""Audit small disconnected shells against all source silhouettes before removal."""
from dataclasses import replace
import numpy as np
import torch
import trimesh

from refine_contours import Kernels,gpu


def groups(mesh,skin):
    components=trimesh.graph.connected_components(mesh.edges_unique,nodes=np.arange(len(mesh.vertices)),engine="scipy")
    links=np.array([name.startswith(("Wheel.","Basket","Detail.")) for name in skin.names])
    protected=(links[skin.ids]&(skin.weights>0)).any(1)
    parts=sorted(components,key=len,reverse=True)
    return [idx for idx in parts[1:] if len(idx)<=8 and
            np.linalg.norm(np.ptp(mesh.vertices[idx],axis=0))<=5. and not protected[idx].any()]


def evidence(seq,angle,mesh,skin,parts):
    """Only credit a fragment with pixels that no larger shell explains."""
    if not parts:return []
    k=Kernels()
    o=seq.orbit
    n,s=len(mesh.vertices),o.canvas_size
    labels=np.zeros(n,int)
    for j,idx in enumerate(parts,1):labels[idx]=j
    if np.any(np.ptp(labels[mesh.faces],axis=1)):raise ValueError("Incomplete component")
    faces=[gpu(mesh.faces[labels[mesh.faces[:,0]]==j],torch.int32) for j in range(len(parts)+1)]
    cameras=gpu(np.stack([np.column_stack([o.basis(d,angle),[*o.anchor,0]]) for d in range(32)]))
    poses=gpu(skin.points(mesh.vertices))
    counts=torch.zeros((len(parts),5),dtype=torch.long,device="cuda")
    for p in range(seq.period):
        proj=torch.empty((1,32,n,3),device='cuda')
        main=torch.zeros((32,s,s),device='cuda',dtype=torch.int32)
        k.call("project",n,32,1,poses[p],cameras,proj,n)
        k.call("depth",len(faces[0]),32,1,proj,faces[0],main,n,len(faces[0]),s)
        ref=gpu(np.stack([np.asarray(seq.frame(d,p).getchannel("A")) for d in range(32)]))>127
        fragment=torch.empty_like(main)
        for i,f in enumerate(faces[1:]):
            fragment.zero_()
            k.call("depth",len(f),32,1,proj,f,fragment,n,len(f),s)
            extra=(main==0)&(fragment!=0)
            hit=extra&ref
            miss=extra&~ref
            counts[i]+=torch.stack([hit.sum(),miss.sum(),(fragment>main).sum(),
                                   hit.flatten(1).any(1).sum(),miss.flatten(1).any(1).sum()])
    return [dict(vertices=len(part),first=int(part.min()),center=mesh.vertices[part].mean(0).tolist(),
                 supported=a,background=b,visible=c,supported_views=x,background_views=y)
            for part,(a,b,c,x,y) in zip(parts,counts.tolist())]


def subset(m,skin,remove):
    if not remove:return m,skin
    keep=np.ones(len(m.vertices),bool)
    keep[np.concatenate(remove)]=False
    discard=~keep[m.faces]
    if (discard.any(1)!=discard.all(1)).any():raise ValueError("Split through an existing shell")
    indices=keep.cumsum()-1
    reduced=trimesh.Trimesh(m.vertices[keep],indices[m.faces[~discard[:,0]]],process=False)
    if not reduced.is_volume or reduced.body_count!=m.body_count-len(remove):
        raise ValueError("Unexpected topology")
    return reduced,replace(skin,weights=skin.weights[keep],ids=skin.ids[keep])


def reject(record):
    # Preserve pieces with repeated support or evidence of an internal detail.
    a,b,c=record["supported"],record["background"],record["visible"]
    return b>0 and a<=2 and b>=50*a and c-a-b<=12


def prune(seq,angle,mesh,skin):
    parts=groups(mesh,skin)
    report=evidence(seq,angle,mesh,skin,parts)
    remove=[]
    for part,record in zip(parts,report):
        record["removed"]=reject(record)
        if record["removed"]:remove.append(part)
    return *subset(mesh,skin,remove),report


def debris(record,frames):
    """Only for detached, intersecting shells with negligible visible support."""
    n=record["vertices"]
    size=record["diameter"]
    a,b,c=record["supported"],record["background"],record["visible"]
    if n>36 or size>22 or not record["crossings"]:return False
    if n<=24 and size<=6.25 and a<=2 and b>=a and c<=frames*.64:return True
    # Longer slivers can contain real details. Require overwhelming background
    # evidence and less than one unexplained interior pixel per view on average.
    return (a<=.02*frames and b>=max(24,8*a) and c-a-b<frames and
            record["supported_views"]<=.012*frames)


def prune_crossings(seq,angle,mesh,skin,*,dense=False):
    from refine_fair import Replay
    from refine_rolling import pieces
    if any(n.startswith(("Wheel.","Basket","Detail.")) for n in skin.names):
        raise ValueError("Check protected components separately")
    parts=pieces(mesh)[1:]
    if not parts:return mesh,skin,[]
    if dense:
        from refine_subframe import affine
        from refine_contact import detect
        field=affine(skin,16)
        v=gpu(mesh.vertices)
        xyz=(field[...,:3]@v[None,:,:,None])[...,0]+field[...,3]
        pairs=detect(Kernels(),torch.cat([xyz,v[None]]).contiguous(),gpu(mesh.faces,torch.int32)).cpu().numpy()
        del field,xyz
    else:
        pairs=Replay(mesh,skin).collisions()
    tri=mesh.faces[pairs[:,1:],0]
    parts=[a for a in parts if len(a)<=36 and np.linalg.norm(np.ptp(mesh.vertices[a],axis=0))<=22.
           and np.isin(tri,a).any()]
    report=evidence(seq,angle,mesh,skin,parts)
    remove=[]
    for part,record in zip(parts,report):
        record.update(crossings=int(np.isin(tri,part).any(1).sum()),
                      diameter=float(np.linalg.norm(np.ptp(mesh.vertices[part],axis=0))))
        if dense:record["substeps"]=16
        record["removed"]=debris(record,seq.period*32)
        if record["removed"]:remove.append(part)
    return *subset(mesh,skin,remove),report
