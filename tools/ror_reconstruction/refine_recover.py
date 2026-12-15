"""Repair regressions in a proposed spline, targeting views with lost pixels."""
import numpy as np
import torch

from refine_contours import Silhouettes,gpu
from refine_correct import poses
from refine_pixels import changed
from refine_subframe import affine


def protect(weights,tags,lower):
    """Preserve all controls touching a newly incorrect pixel at a degraded key."""
    if tags.shape[0]!=len(weights) or lower.shape!=(len(weights),):
        raise ValueError("Phase count")
    return ((weights.T>0).float()@((tags>=2)&lower[:,None]).float())>0.


@torch.no_grad()
def salvage(seq,mesh,skin,reference,weights,trial,decline,tick):
    views=np.flatnonzero(decline.any(1))
    if not len(views):raise ValueError("No regression")
    model=Silhouettes(seq,30,mesh,views.tolist())
    A=affine(skin,1).contiguous()
    v=gpu(mesh.vertices)
    B=(A[...,:3]@v[None,:,:,None])[...,0]+A[...,3]
    w=gpu(weights)
    ref=gpu(reference)
    q=gpu(trial).clone()
    def check(sh):
        points=poses(A,B,w,sh).contiguous()
        score=model.forces(points,per_view=True)[1]
        return points,score
    before,old=check(ref)
    lower=gpu(decline[views].T.copy(),torch.bool)
    records=[]
    for i in range(10):
        after,score=check(q)
        bad=(score<old)
        if i==0:bad|=lower
        where=torch.stack(torch.where(bad),1).cpu().numpy()
        tick(("target",i,[(int(views[d]),int(p),float(old[p,d]),float(score[p,d])) for p,d in where][:10]))
        if not len(where):break
        tags=changed(model,before,after)
        keep=protect(w,tags,bad.any(1))
        actual=keep&(ref!=q).any(-1)
        if i>=6 or not actual.any():
            keep=(w[bad.any(1)].sum(0)>0)[:,None].expand_as(keep)
            actual=keep&(ref!=q).any(-1)
        if not actual.any():raise ValueError("No recoverable controls")
        q[actual]=ref[actual]
        record=dict(keys=[[int(views[d]),int(p)] for p,d in where],controls=int(actual.sum()))
        records.append(record)
        tick(("recover",record))
    else:raise ValueError("Cannot recover lost projections")
    return q.cpu().numpy(),records


def recover(seq,mesh,skin,reference,weights,src,digest,folder,settings,tick):
    import json
    from night_worker import sha
    from refine_suite import verified
    if not verified(folder):raise ValueError("Check proposed export")
    def read(base,file):return json.loads((base/(file+".json")).read_bytes())
    rec=read(folder,"report")
    parent=read(src,"report")
    data=read(folder,"corrective")
    fit=data["coverage"]
    if (rec["registration"]!=parent["registration"] or rec["angle"]!=parent["angle"]
            or rec["previous_hash"]!=parent["previous_hash"]
            or data["parent"]!=dict(hash=digest,version=src.parent.name) or fit["source"]!=digest
            or fit["output"]!=sha(folder/"walk.glb") or "recovery" in fit
            or (fit["steps"],fit["cap"])!=settings or "attachment" in data):
        raise ValueError("Different source, settings or controls")
    with np.load(folder/"correction.npz") as pack:
        if (not np.array_equal(pack["weights"],weights) or not np.array_equal(pack["base"],mesh.vertices)
                or reference.shape!=pack["shape"].shape or not np.isfinite(pack["shape"]).all()):
            raise ValueError("Unrelated corrective poses")
        trial=pack["shape"]
    def scores(base):
        score=np.array(read(base,"scores")["values"])[:,:,1,0]
        if score.shape!=(32,seq.period) or not np.isfinite(score).all():raise ValueError("Invalid scores")
        return score
    decline=scores(folder)<scores(src)
    q,log=salvage(seq,mesh,skin,reference,weights,trial,decline,tick)
    return q,dict(version=folder.parent.name,glb=fit["output"],decline=np.argwhere(decline).tolist(),steps=log)