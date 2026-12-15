"""Correct crossings inside local folds over an entire rigged cycle."""
from dataclasses import replace
import numpy as np
import torch

from refine_contact import Contact,normal
from refine_contours import gpu
from refine_fair import Replay,graph,patch_mask


class Hinges(Contact):
    @torch.no_grad()
    def refresh(self,xyz):
        self.detected=super().refresh(xyz).cpu().numpy()
        t,u,v,d=self.entries
        # The nearest edge direction may tunnel further through an opposing
        # surface. For non-local pairs prefer the outward directions.
        a,b=xyz[t[:,None],u],xyz[t[:,None],v]
        nx,ny=normal(a),normal(b)
        separated=(xyz[-1,u].mean(1)-xyz[-1,v].mean(1)).norm(dim=1)>6.
        far=separated&((nx*ny).sum(-1)<.45)&(t!=len(xyz)-1)
        outward=torch.nn.functional.normalize(ny-nx,dim=-1)
        self.entries=(t,u,v,torch.where(far[:,None],outward,d))


def untangle(m,skin,tick,iterations=160,protected=()):
    rep=Replay(m,skin)
    xyz=torch.cat([rep.base,gpu(m.vertices)[None]])
    def cost(pairs):
        counts=np.bincount(pairs[:,0],minlength=len(xyz))
        return len(pairs)-int(counts[-1]),int(counts[:-1].max()),int(counts[-1])
    from refine_contact import detect
    orig=detect(rep.k,xyz,rep.faces).cpu().numpy()
    start=cost(orig)
    stats=dict(before=start,after=start)
    if not len(orig):return m,skin,stats
    mask=patch_mask(m,orig,graph(m))
    fixed=np.array([n.startswith(("Wheel.","Basket")) or
                    (n.startswith("Detail.") and n not in ("Detail.Frame","Detail.Support")) for n in skin.names])
    mask[(fixed[skin.ids]&(skin.weights>0)).any(1)]=0.
    mask[list(protected)]=0.
    idx=np.flatnonzero(mask>0.)
    if not len(idx):return m,skin,stats
    tick(("hinges",start,len(idx)))
    free=gpu(idx,torch.long)
    scope=gpu(mask[idx,None])
    ref=gpu(m.vertices[idx])
    joints=gpu(skin.ids[idx],torch.long)
    bind=rep.v[joints]
    weights=gpu(skin.weights[idx])
    r=rep.rotation[:,joints]
    p=rep.origin[:,joints]
    initial=xyz.clone()
    i,j,k=gpu(m.faces[(mask[m.faces]>0).any(1)],torch.long).T
    edges=m.edges_unique
    h,l=gpu(edges[(mask[edges]>0).any(1)],torch.long).T
    def cross(v):
        return torch.linalg.cross(v[:,j]-v[:,i],v[:,k]-v[:,i])
    old=cross(initial)
    area=old.norm(dim=-1).clamp_min(.01)
    normals=old/area[:,:,None]
    before=initial[:,l]-initial[:,h]
    length=before.norm(dim=-1)
    shape=torch.zeros_like(ref,requires_grad=True)
    links=torch.zeros_like(weights,requires_grad=True)
    opt=torch.optim.Adam([dict(params=[shape],lr=.048),dict(params=[links],lr=.028)])
    contacts=Hinges(rep)
    best=start
    found=None
    for it in range(iterations+1):
        rest=ref+scope*shape
        w=weights*torch.exp((links*scope).clamp(-1.6,1.6))
        w=w/w.sum(1,keepdim=True)
        poses=(((r@(rest[:,None]-bind)[None,:,:,:,None])[...,0]+p)*w[None,:,:,None]).sum(2)
        data=torch.cat([poses,rest[None]])
        v=initial.clone()
        v[:,free]=data
        xyz=v.detach()
        if it%6==0 or it==iterations:
            contacts.refresh(xyz)
            score=cost(contacts.detected)
            if score[0]<=best[0] and score[1]<=start[1] and score[2]<=best[2] and score!=best:
                peak=(data-initial[:,free]).norm(dim=-1).max().item()
                if peak<5.5:
                    trial=m.copy()
                    trial.vertices[idx]=rest.detach().cpu().numpy()
                    if (trial.is_volume and abs(trial.volume/m.volume-1)<.006 and
                        (trial.face_normals*m.face_normals).sum(-1).min()>.20):
                        new=replace(skin,weights=skin.weights.copy())
                        new.weights[idx]=w.detach().cpu().numpy()
                        best=score
                        found=(trial,new)
                        stats.update(after=score,iterations=it,max_motion_px=peak)
                        if it%30==0 or score==(0,0,0):tick(("hinges",it,score,round(peak,3)))
            if best==(0,0,0):break
        if it==iterations:break
        # Keep the original metric and triangle orientation for every subframe.
        diff=data-initial[:,free]
        change=v[:,l]-v[:,h]-before
        strain=(change+before).norm(dim=-1)-length
        signed=(cross(v)*normals).sum(-1)
        deficit=(.42*area-signed).relu()
        protect=(deficit.square()/area.clamp_min(.1))
        collision=contacts.loss(v)
        penalty=(.003*change.square().sum()+.012*strain.square().sum()+.0005*diff.square().sum()+
                 .3*(strain.abs()-.28*length).relu().square().sum()+1.5*protect.sum()+
                 200.*protect[-1].sum()+15.*(diff.norm(dim=2)-4.35).relu().square().sum())
        opt.zero_grad(set_to_none=True)
        (collision*2.+penalty).backward()
        for g,rate in zip(opt.param_groups,[.048,.028]):g["lr"]=rate*(1.-.94*it/iterations)
        opt.step()
    if found is None:return m,skin,stats
    return *found,stats


def resolve(m,skin,tick,passes=3,protected=()):
    """Bound the combined edit over repeated passes, including motion of the affected area."""
    reference=skin.points(m.vertices)
    history=[]
    for _ in range(passes):
        trial,pose,record=untangle(m,skin,tick,iterations=190,protected=protected)
        history.append(record)
        if trial is m:break
        diff=np.linalg.norm(pose.points(trial.vertices)-reference,axis=2)
        record.update(cumulative_mean_px=float(diff.mean()),cumulative_max_px=float(diff.max()))
        if diff.mean()>.20 or diff.max()>14.:
            record["discarded"]=True
            break
        m,skin=trial,pose
        if record["after"]==(0,0,0):break
    return m,skin,history