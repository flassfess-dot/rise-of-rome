"""Shorten interpolation paths for selected surface controls without changing source keys."""
from dataclasses import replace
import numpy as np
from refine_fair import Replay


def reroot(skin,links):
    """Preserve global transforms on keys, change only interpolation of surface joints."""
    parents=list(skin.parents)
    for j in links:
        if j>0 and skin.names[j].startswith("Surface."):
            parents[j]=0
    return replace(skin,parents=parents)


def ease(mesh,skin,tick,substeps=4):
    """Avoid parent-axis sweep on subframes. Keep anatomical chains intact."""
    ref=Replay(mesh,skin,substeps)
    hits=ref.collisions()
    n=len(ref.base)
    def score(pairs):
        times=np.bincount(pairs[:,0],minlength=n)
        return [len(pairs),int(times.max()),int((times>0).sum())]
    initial=score(hits)
    best=initial
    result=skin
    record=dict(substeps=substeps,before=initial,after=initial,changed=[])
    if not len(hits):return skin,record
    raw=hits[hits[:,0]%substeps!=0]
    if not len(raw):return skin,record
    vertices=np.unique(mesh.faces[raw[:,1:]])
    links={int(j) for j in skin.ids[vertices][skin.weights[vertices]>0]}
    family=set(links)
    for j in links:
        while j>0:
            j=skin.parents[j]
            family.add(j)
    candidates=[{j} for j in sorted(links) if skin.parents[j]>0 and skin.names[j].startswith("Surface.")]
    if len(candidates)>14:candidates=[]
    candidates.extend([links,family,range(len(skin.names))])
    tested=set()
    for change in candidates:
        proposal=reroot(skin,change)
        key=tuple(proposal.parents)
        if key in tested or proposal.parents==skin.parents:continue
        tested.add(key)
        replay=Replay(mesh,proposal,substeps,ref.k)
        alt=replay.collisions()
        trial=score(alt)
        if trial[0]<best[0] and trial[1]<=initial[1] and trial[2]<=initial[2]:
            diff=(replay.base-ref.base).norm(dim=-1)
            key_error=float(diff[::substeps].max())
            if key_error>.001:raise ValueError("A source key moved")
            changed=[skin.names[i] for i,(p,q) in enumerate(zip(skin.parents,key)) if p!=q]
            peak=float(diff.max())
            mean=float(diff.mean())
            if peak>4. or mean>.05:continue
            best=trial
            result=proposal
            record.update(after=best,changed=changed,peak_px=peak,mean_px=mean,key_error_px=key_error)
            tick(("interpolation",initial,best,len(changed),peak,mean))
        del replay
        if not best[0]:break
    return result,record