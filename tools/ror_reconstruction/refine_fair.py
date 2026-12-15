"""Improve a localized fold by adjusting the binding on a fixed skeleton."""
from dataclasses import replace
import numpy as np
from scipy import sparse
import torch

from refine_subframe import subposes
from refine_contours import Kernels, gpu
from refine_contact import detect


def graph(mesh):
    a,b=mesh.edges_unique.T
    weights=1./mesh.edges_unique_length.clip(.3)
    mat=sparse.csr_matrix((weights,(a,b)),shape=(len(mesh.vertices),)*2)
    mat=mat+mat.T
    return sparse.diags(1./np.asarray(mat.sum(1)).reshape(-1))@mat


class Replay:
    def __init__(self,m,skin,substeps=4,kernels=None):
        r,p=subposes(skin,substeps)
        self.rotation=gpu(r)
        self.origin=gpu(p)
        self.v=gpu(skin.joints)
        self.faces=gpu(m.faces,torch.int32)
        self.k=kernels if kernels is not None else Kernels()
        self.xyz=torch.zeros((len(p),len(m.vertices),3),device="cuda")
        self.base=self.positions(m.vertices,skin.ids,skin.weights)
        self.xyz.copy_(self.base)

    def positions(self,verts,ids,weights):
        links=gpu(ids,torch.long)
        local=gpu(verts)[:,None]-self.v[links]
        values=gpu(weights)
        result=torch.zeros((len(self.rotation),len(links),3),device="cuda")
        for a in range(0,len(self.rotation),32):
            for i in range(4):
                j=links[:,i]
                point=(self.rotation[a:a+32,j]@local[None,:,i,:,None])[...,0]+self.origin[a:a+32,j]
                result[a:a+32]+=point*values[None,:,i,None]
        return result

    def collisions(self):
        hits=[]
        for i in range(0,len(self.xyz),180):
            batch=detect(self.k,self.xyz[i:i+180],self.faces).cpu().numpy()
            batch[:,0]+=i
            hits.append(batch)
        return np.vstack(hits)


def patch_mask(m,hot,A):
    alpha=np.zeros(len(m.vertices))
    alpha[np.unique(m.faces[hot[:,1:]])]=1.
    for scale in [.9,.65,.3,.1]:
        alpha=np.maximum(alpha,scale*((A@alpha)>0))
    return alpha


def blend_weights(w):
    ids=np.argpartition(-w,3,axis=1)[:,:4]
    subset=np.take_along_axis(w,ids,axis=1)
    order=np.argsort(-subset,axis=1)
    return np.take_along_axis(ids,order,axis=1),np.take_along_axis(subset,order,axis=1)/subset.sum(axis=1,keepdims=True)


def preserve_faces(v,faces,trial,threshold=.13):
    """Reject the local edit around any degenerate or turned rest triangle."""
    def cross(x):
        a,b,c=x[faces].transpose(1,0,2)
        return np.cross(b-a,c-a)
    normal=cross(v)
    area=(normal*normal).sum(1)
    if np.any(area<=0):raise ValueError("Degenerate input")
    trial=trial.copy()
    for _ in range(12):
        changed=cross(trial)
        scale=np.sqrt(area*np.maximum(area,(changed*changed).sum(1)))
        bad=(normal*changed).sum(1)<threshold*scale
        if not bad.any():return trial
        reject=faces[bad].ravel()
        trial[reject]=v[reject]
    return v.copy()


def fair(m,skin,tick,protected=()):
    """Only alter the neighborhood of folded triangles. Evaluate every proposed
    binding on all four samples per key, including the loop wraparound.
    """
    rep=Replay(m,skin)
    hot=rep.collisions()
    def score(pairs):
        return len(pairs),int(np.bincount(pairs[:,0],minlength=len(rep.xyz)).max())
    initial=score(hot)
    info=dict(before=initial,after=initial)
    if not len(hot):return m,skin,info
    A=graph(m)
    mask=patch_mask(m,hot,A)
    locked=np.array([name.startswith(("Wheel.","Detail.","Basket")) for name in skin.names])
    fixed=(locked[skin.ids]&(skin.weights>0)).any(1)
    fixed[list(protected)]=True
    mask[fixed]=0.
    take=np.flatnonzero(mask>0)
    if not len(take):return m,skin,info
    tick(("fold",initial,len(take)))
    full=np.zeros((len(m.vertices),len(skin.names)))
    np.add.at(full,(np.arange(len(full))[:,None],skin.ids),skin.weights)
    # Never introduce an attachment to a rigid component via a neighboring weight.
    full[:,locked]=0.
    base=np.array(m.vertices)
    ti=gpu(take,torch.long)
    offsets=mask[take,None]
    active=m.faces[(mask[m.faces]>0).any(1)]
    neighborhood=A[take]
    best=(*initial,0.)
    found=None
    for strength,smooth in [(.4,.55),(.24,.45),(.55,.45),(0.,.5),(.15,.32),(.68,.28)]:
        w=full.copy()
        v=base.copy()
        for i in range(1,17):
            w[take]+=strength*offsets*(neighborhood@w-w[take])
            v[take]+=smooth*offsets*(neighborhood@v-v[take])
            if i not in (1,2,4,6,7,8,10,12,16):continue
            ids,weights=blend_weights(w[take])
            candidate=preserve_faces(base,active,v)
            rep.xyz[:,ti]=rep.positions(candidate[take],ids,weights)
            shift=(rep.xyz[:,ti]-rep.base[:,ti]).norm(dim=2)
            avg,peak=shift.mean().item(),shift.max().item()
            if avg>.6 or peak>2.8:continue
            hit=rep.collisions()
            count,maximum=score(hit)
            key=(count,maximum,avg+.04*peak)
            if key>=best or maximum>initial[1] or count>=initial[0]:continue
            trial=m.copy()
            trial.vertices=candidate
            if not trial.is_volume or abs(trial.volume/m.volume-1.)>.005:continue
            modified=replace(skin,weights=skin.weights.copy(),ids=skin.ids.copy())
            modified.ids[take]=ids
            modified.weights[take]=weights
            best=key
            found=(trial,modified)
            info.update(after=key[:2],weight_rate=strength,rest_rate=smooth,iterations=i,
                        affected=len(take),mean_motion_px=avg,max_motion_px=peak)
            tick(("fair",i,strength,smooth,count,maximum,round(avg,3),round(peak,3)))
    if found is None:return m,skin,info
    return *found,info


def finish(m,skin,tick,protected=()):
    from refine_subframe import repair
    history=[]
    for _ in range(2):
        m,skin,detail=fair(m,skin,tick,protected)
        history.append(detail)
        if detail["after"]==detail["before"] or not detail["after"][0]:break
        m,extra=repair(m,skin,tick,iterations=95)
        detail["repair"]=extra
        if extra[-1][2]==0:break
    return m,skin,history