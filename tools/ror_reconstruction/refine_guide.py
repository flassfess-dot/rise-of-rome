"""Stabilize the skin around a moving narrow component using a shared guide bone."""
from dataclasses import replace
import numpy as np


def support(mesh,skin,width=7.,core=1.65):
    if "Detail.Support" in skin.names:raise ValueError("This rig already has a guide")
    if width<=0 or core<0:raise ValueError("Invalid support falloff")
    j=skin.names.index("Detail.01")
    line=skin.ids[:,0]==j
    if not line[-2:].all():raise ValueError("Missing end caps")
    start,end=mesh.vertices[-2:]
    axis=(end-start)/np.linalg.norm(end-start)
    u=np.clip((mesh.vertices-start)@axis,0.,np.linalg.norm(end-start))
    offset=mesh.vertices-start-u[:,None]*axis
    radial=np.linalg.norm(offset,axis=1)
    amount=(1.-np.clip((radial-core)/width,0.,1.))
    amount[line]=0.
    guide=len(skin.names)
    out=replace(skin,weights=skin.weights.copy(),ids=skin.ids.copy(),
                names=skin.names+["Detail.Support"],parents=skin.parents+[skin.parents[j]],
                joints=np.vstack([skin.joints,skin.joints[j]]),tips=np.vstack([skin.tips,skin.tips[j]]),
                world=np.concatenate([skin.world,skin.world[:,j:j+1]],axis=1),
                pos=np.concatenate([skin.pos,skin.pos[:,j:j+1]],axis=1))
    # Keep four weights including the guide when its influence is significant.
    ids=np.column_stack([skin.ids,np.full(len(amount),guide)])
    weights=np.column_stack([skin.weights*(1-amount[:,None]),amount])
    take=np.argsort(-weights,axis=1)[:,:4]
    active=(amount>0)
    out.ids[active]=np.take_along_axis(ids,take,axis=1)[active]
    selected=np.take_along_axis(weights,take,axis=1)
    out.weights[active]=(selected/selected.sum(1,keepdims=True))[active]
    if not np.allclose(out.weights.sum(1),1.):raise ValueError("Invalid skin weights")
    return out


def continuation_guide(mesh,skin,name):
    # The long sheet has a wider area of relative motion.
    width=13. if name=="composite_bowman" else 7.
    return support(mesh,skin,width),dict(width=width,core=1.65,joint="Detail.Support")


def residue(record):
    hit,miss,seen=record["supported"],record["background"],record["visible"]
    if record["diameter"]>6.25 or record["vertices"]>24 or not seen:return False
    # Small disconnected, interpenetrating shells and obvious floating outliers.
    if hit<=6 and miss>=max(1000,100*hit):return True
    if hit>3 or record["diameter"]>3.:return False
    return (record["crossings"]>=3 and seen<300) or (seen<=15 and miss>hit)


def prune_residue(seq,angle,mesh,skin):
    from refine_islands import evidence,subset
    from refine_rolling import pieces
    from refine_fair import Replay
    line=skin.names.index("Detail.01")
    candidates=[g for g in pieces(mesh)[1:] if len(g)<=24 and
                not np.any(skin.ids[g]==line) and np.linalg.norm(np.ptp(mesh.vertices[g],axis=0))<=6.25]
    if not candidates:return mesh,skin,[]
    records=evidence(seq,angle,mesh,skin,candidates)
    hits=Replay(mesh,skin).collisions()
    tri=mesh.faces[hits[:,1:],0]
    remove=[]
    for g,r in zip(candidates,records):
        r.update(crossings=int(np.isin(tri,g).any(1).sum()),
                 diameter=float(np.linalg.norm(np.ptp(mesh.vertices[g],axis=0))))
        r["removed"]=residue(r)
        if r["removed"]:remove.append(g)
    return *subset(mesh,skin,remove),records