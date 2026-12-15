"""Refine poorly fitting skin regions without changing the bind surface or adding vertex weights."""
from dataclasses import replace
import numpy as np

from refine_contours import Silhouettes,gpu


def split_patch(points,weights,forces):
    # Consider planes along all three principal directions of this influence.
    # The improvement estimates the work gained from two independent translations
    # instead of one, across the entire cycle. Cut positions remain fixed in bind space.
    center=np.average(points,axis=0,weights=weights)
    v=points-center
    _,axes=np.linalg.eigh((v.T*weights)@v)
    response=forces.transpose(1,0,2).reshape(len(v),-1)*weights[:,None]
    total=response.sum(0)
    mass=weights@weights
    if mass<3:return None
    best=None
    for axis in axes.T:
        x=v@axis
        if np.ptp(x)<1.5:continue
        order=np.argsort(x)
        prefix=np.cumsum(weights[order]**2)
        cuts=np.searchsorted(prefix,mass*np.array([.25,.5,.75]))
        for cut in np.unique(cuts):
            selected=x<=x[order[cut]]
            if min(selected.sum(),len(v)-selected.sum())<8:continue
            w=weights[selected]@weights[selected]
            if min(w,mass-w)<.9:continue
            force=response[selected].sum(0)
            gain=np.linalg.norm(force-w/mass*total)**2*(1/w+1/(mass-w))
            if best is None or gain>best[0]:best=float(gain),selected
    return best


def refine_controls(vertices,skin,gradient,count):
    if count<=0 or len(skin.names)+count>256:raise ValueError("Invalid joint budget")
    if gradient.shape!=(len(skin.world),len(vertices),3):raise ValueError("Invalid silhouette forces")
    if not np.isfinite(gradient).all():raise ValueError("Nonfinite silhouette forces")
    groups=[]
    for j,label in enumerate(skin.names):
        if not label.startswith("Surface."):continue
        idx,col=np.where((skin.ids==j)&(skin.weights>0.))
        if len(idx)<16:continue
        proposal=split_patch(vertices[idx],skin.weights[idx,col],gradient[:,idx])
        if proposal and proposal[0]>1.e-10:
            score,sel=proposal
            groups.append((score,j,idx[sel],col[sel]))
    groups=sorted(groups,key=lambda row:(-row[0],row[1]))[:count]
    if not groups:raise ValueError("No supported patch to split")
    ids=skin.ids.copy()
    names=list(skin.names)
    parents=list(skin.parents)
    joints,tips,world,pos=[],[],[],[]
    details=[]
    for score,j,idx,col in groups:
        k=len(names)
        weights=skin.weights[idx,col]
        center=np.average(vertices[idx],axis=0,weights=weights)
        shift=center-skin.joints[j]
        ids[idx,col]=k
        names.append(f"Surface.Patch.{k:03}")
        parents.append(j)
        joints.append(center)
        tips.append(skin.tips[j]+shift)
        world.append(skin.world[:,j])
        pos.append(skin.pos[:,j]+skin.world[:,j]@shift)
        details.append(dict(parent=skin.names[j],name=names[-1],vertices=len(idx),score=score))
    rig=replace(skin,ids=ids,names=names,parents=parents,
        joints=np.vstack((skin.joints,joints)),tips=np.vstack((skin.tips,tips)),
        world=np.concatenate((skin.world,np.stack(world,axis=1)),axis=1),
        pos=np.concatenate((skin.pos,np.stack(pos,axis=1)),axis=1))
    if not np.allclose(rig.points(vertices),skin.points(vertices),atol=.00002,rtol=0.):
        raise ValueError("Initial pose changed")
    return rig,details


def adaptive(seq,angle,mesh,skin,count):
    solver=Silhouettes(seq,angle,mesh)
    grad,_=solver.forces(gpu(skin.points(mesh.vertices)),limit=1.5,fine=2.1)
    return refine_controls(mesh.vertices,skin,grad.cpu().numpy(),count)