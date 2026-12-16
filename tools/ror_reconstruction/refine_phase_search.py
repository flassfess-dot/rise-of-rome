"""Short steps along the contour gradient, scored on all cameras by the CPU player."""
import numpy as np
import torch

from night_hull import render
from refine_contours import Silhouettes,gpu
from refine_subframe import affine


def rank(scores,reference):
    residual=np.asarray(scores)-np.asarray(reference)
    if residual.shape!=(32,) or not np.isfinite(residual).all():
        raise ValueError("Check phase scores")
    return (np.minimum(residual,0.).sum(),-int((residual<0.).sum()),residual.sum())


def choose(proposals,initial,reference):
    best=rank(initial,reference)
    index=None
    for j,candidate in enumerate(proposals):
        merit=rank(candidate,reference)
        if merit>best:best,index=merit,j
        if best[0]==0.:break
    return index


class Search:
    def __init__(self,probe,mesh,skin,anchor,cap):
        self.probe=probe
        self.model=Silhouettes(probe.seq,30,mesh)
        self.anchor=gpu(anchor)
        self.cap=cap
        self.original=gpu(mesh.vertices)
        self.field=affine(skin,1)
        self.basis=np.stack([probe.seq.orbit.basis(d,30) for d in range(32)])

    def scores(self,q,i,source,views=range(32)):
        probe=self.probe
        o=probe.seq.orbit
        v=probe.frame(i,q)
        _,tri,uv,tex,_=probe.original
        result=[]
        for d in views:
            b=self.basis[d]
            x=(v/probe.scale)@b.T
            x[:,:2]+=o.anchor
            a=render(probe.lib,x.astype(np.float32),tri,uv,tex,o.canvas_size)[:,:,3]>127
            target=source[d]
            result.append((a&target).sum()/(a|target).sum())
        return np.array(result)

    def local(self,cur,base,a,frozen,vertices,d):
        """Try sliding the responsible patch together when gradient steps stall."""
        from refine_silhouette_fit import bound
        from refine_guard_correct import soften
        mask=torch.zeros_like(frozen)
        mask[sorted(vertices)]=True
        falloff=1.-soften(self.model.faces.long(),mask,2)
        falloff[frozen]=0.
        region=torch.where(falloff>0.)[0]
        if not len(region):return
        for radius in (.0004,.003,.012,.026,.046,.078):
            for axis in self.basis[d][:2]:
                axis=gpu(axis)
                delta=(a[region].transpose(-1,-2)@axis)*falloff[region,None]
                for sign in (-1.,1.):
                    x=cur.clone()
                    trial=x[region]+(radius*sign)*delta
                    x[region]=base[region]+bound(trial-base[region],self.cap)
                    yield x.cpu().numpy()

    def clusters(self,cur,base,g):
        """Reduce the footprint when unrelated contours in other views are already close."""
        from refine_silhouette_fit import bound
        norms=g.norm(dim=-1)
        ids=norms.topk(min(32,len(norms))).indices
        ids=ids[norms[ids]>.0001]
        if not len(ids):return
        for radius in (.018,.05,.09,.13):
            for size in (6,1):
                for block in ids.split(size):
                    x=cur.clone()
                    delta=g[block]/norms[block,None]
                    trial=cur[block]-radius*delta
                    x[block]=base[block]+bound(trial-base[block],self.cap)
                    yield x.cpu().numpy()

    def feasible(self,i,x):
        from refine_guard_correct import triangle_ratios
        field=self.field[i]
        v=self.original
        q=gpu(x)
        if q.norm(dim=1).max()>1.00001:return False
        def pose(p):return (field[...,:3]@p[...,None])[...,0]+field[...,3]
        old=torch.stack([v,pose(v)])
        new=torch.stack([v+q,pose(v+q)])
        ratio,length=triangle_ratios(old,new,self.model.faces.long(),self.model.edges[:,:2].long())
        return bool((ratio>=.43).all() and (length>=.70).all() and (length<=1.30).all())

    @torch.no_grad()
    def adjust(self,q,fixed,iteration,*,threshold=0.):
        from refine_silhouette_fit import bound
        best=q.copy()
        changed=set()
        p=self.probe
        for i in sorted(p.phases):
            score=p.score[:,i]
            ref=np.maximum(p.ref[:,i],threshold)
            target=np.stack([np.asarray(p.seq.frame(d,i).getchannel("A"))>127 for d in range(32)])
            cur=gpu(q[i])
            frozen=gpu(fixed[i],torch.bool)
            field=self.field[i]
            a=field[...,:3]
            base=self.anchor[i]
            for j in range(10 if threshold else 3):
                xyz=((a@(self.original+cur)[...,None])[...,0]+field[...,3]).contiguous()
                weak=np.flatnonzero(score<ref)
                if not len(weak):break
                cams=self.model.cams[weak].contiguous()
                data=self.model.sdf[i:i+1,weak].contiguous()
                grad,_=self.model._slice(xyz[None],1.,cams,data,4. if (iteration+j)%2==0 else 3.32)
                g=(a.transpose(-1,-2)@grad[0,...,None])[...,0]
                g[frozen]=0.
                unit=g/g.norm(dim=-1,keepdim=True).clamp_min(.015)
                steps=(.001,.0035,.009,.018,.036,.058)
                def trial(r):
                    updated=base+bound(cur-r*unit-base,self.cap)
                    updated[frozen]=base[frozen]
                    return updated.cpu().numpy()
                tests=[]
                def candidates():
                    for r in steps:
                        x=trial(r)
                        if threshold and not self.feasible(i,x):continue
                        result=self.scores(x,i,target)
                        tests.append((x,result))
                        yield result
                index=choose(candidates(),score,ref)
                if index is None and j==2 and len(weak)==1 and p.phases[i]:
                    d=int(weak[0])
                    for x in self.local(cur,base,a,frozen,p.phases[i],d):
                        if self.scores(x,i,target,[d])[0]<=score[d]:continue
                        result=self.scores(x,i,target)
                        if rank(result,ref)>rank(score,ref):
                            index=len(tests)
                            tests.append((x,result))
                            break
                if threshold and index is None and len(weak)==1 and j in (1,2,6):
                    d=int(weak[0])
                    for x in self.clusters(cur,base,g):
                        if self.scores(x,i,target,[d])[0]<=score[d] or not self.feasible(i,x):continue
                        result=self.scores(x,i,target)
                        if rank(result,ref)>rank(score,ref):
                            index=len(tests)
                            tests.append((x,result))
                            break
                if index is None:continue
                best[i],score=tests[index]
                cur=gpu(best[i])
                changed.add(i)
        return best,changed