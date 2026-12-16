"""Bound strain between keys. Check the actual cyclic interpolation after each repair."""
import numpy as np
import torch

from refine_contact import detect
from refine_contours import gpu
from refine_correct import phase_schedule,poses
from refine_guard_correct import triangle_ratios,project_shape,soften
from refine_impact import sweep
from refine_pilot_fit import prepare,acc,clamp_step,lower_radii,bound,length,metric
from refine_subframe import affine


def violations(x,cur,base,xyz,faces,edges):
    bad_f,bad_e=[],[]
    worst=torch.tensor([1.,1.,0.],device=x.device)
    for start in [-1,*range(0,len(base),32)]:
        if start<0:
            old=x.expand_as(cur)
            new=old+cur
        else:
            old,new=base[start:start+32],xyz[start:start+32]
        r,e=triangle_ratios(old,new,faces,edges)
        for mask,index,group in ((r<.433,faces,bad_f),((e<.703)|(e>1.297),edges,bad_e)):
            t,slot=torch.where(mask)
            if len(slot):
                ids=t+(len(base) if start<0 else start)
                group.append(torch.cat([ids[:,None],index[slot]],1))
        worst[0]=torch.minimum(worst[0],r.min())
        worst[1]=torch.minimum(worst[1],e.min())
        worst[2]=torch.maximum(worst[2],e.max())
    return bad_f,bad_e,worst


def feet(cur,field,base,new,steps):
    # Project onto the planted foot's actual support plane even if a different
    # toe becomes the lowest point of the sole between animation keys.
    z0,i=base[:,:,2].min(1)
    z1,j=new[:,:,2].min(1)
    t=torch.where((z1-z0).abs()>.27)[0]
    if not len(t):return
    ids=torch.where(z1[t]>z0[t],i[t],j[t])
    grad=field[t,ids,2,:3]
    dz=new[t,ids,2]-z0[t]
    move=(dz.clamp(-.205,.205)-dz)
    direction=grad*move[:,None]/grad.square().sum(1,keepdim=True).clamp_min(.01)
    total=torch.zeros_like(cur)
    count=torch.zeros_like(cur[:,:,:1])
    u=(t%steps)/steps
    for off,w in ((0,1-u),(1,u)):
        key=(t//steps+off)%len(cur),ids
        total.index_put_(key,direction*w[:,None],accumulate=True)
        count.index_put_(key,w[:,None].square(),accumulate=True)
    cur.add_(total/count.clamp_min(.62))


def restrict(cur,budget,groups,steps,factor):
    for group in groups:
        for record in group:
            ids=record[:,1:]
            t=record[:,0]
            key=torch.where(t>=len(cur)*steps,t-len(cur)*steps,t//steps)
            for off in (-1,0,1,2):
                k=(key[:,None]+off)%len(cur),ids
                budget[k]=torch.minimum(budget[k],factor*length(cur[k]))


def retreat(cur,budget,faces,groups,pairs,rep):
    # Taper together in time. Abrupt isolated clamps cause creases and re-entry.
    bad=torch.zeros(len(cur[0]),device=cur.device,dtype=torch.bool)
    if len(pairs):bad[faces[pairs[:,1:]].flatten()]=True
    for group in groups:
        for record in group:bad[record[:,1:].flatten()]=True
    alpha=soften(faces,bad,6 if rep<22 else 9)
    gain=.21 if rep<14 else .35 if rep<25 else 1.
    scale=1.-gain*(1.-alpha)
    cur.mul_(scale[None,:,None])
    budget.mul_(scale[None,:,None])


@torch.no_grad()
def guard(model,mesh,sk,delta,limits,steps=16,*,reference_shape=None,local=False):
    if local and reference_shape is not None:
        raise ValueError('Local relaxation requires a zero reference shape')
    x=gpu(mesh.vertices)
    cur=gpu(delta).clone()
    field=affine(sk,steps)
    base=((field[...,:3]@x[None,:,:,None])[...,0]+field[...,3]).contiguous()
    w=gpu(phase_schedule(len(cur),len(cur),steps))
    active=model.faces
    faces=active.long()
    edges=model.edges[:,:2].long()
    budget=gpu(limits).clone()
    if budget.shape!=cur.shape[:2]+(1,):raise ValueError("Check limits")
    a=field[::steps,:,:,:3]
    b=base[::steps].contiguous()
    support=.244+.8*(b[:,:,2:3]-b[:,:,2:3].amin(1,keepdim=True))
    if reference_shape is None:
        origin=torch.zeros_like(cur)
        cap=budget
    else:
        origin=gpu(reference_shape)
        cap=prepare(model,sk,mesh)[3][None,:,None]
    reference=x.expand_as(cur).contiguous()
    live=(budget[:,:,0].amax(0)>0).int()
    def clip(q):
        value=clamp_step(q,a,cap,support)
        return origin+bound(value-origin,budget) if reference_shape is not None else value
    def local(q):return (a.transpose(-1,-2)@q[...,None])[...,0]
    history=[]
    for rep in range(40):
        xyz=poses(field,base,w,cur).contiguous()
        bad_f,bad_e,stats=violations(x,cur,base,xyz,faces,edges)
        h=xyz[::steps]-b
        acceleration=float(length(acc(h)).max())
        drift=float((xyz[:,:,2].amin(1)-base[:,:,2].amin(1)).abs().max())
        clean=not bad_f and not bad_e and acceleration<.65 and drift<=.3
        if clean:
            hits=gpu(sweep(model.k,mesh,sk,cur.cpu().numpy(),128,keywise=True),torch.long)
            rate=128
        else:
            hits=detect(model.k,xyz,active)
            rate=steps
        row=dict(rate=rate,contacts=len(hits),area=float(stats[0]),shortest=float(stats[1]),
                 longest=float(stats[2]),acceleration=acceleration,support=drift,
                 bad_f=sum(map(len,bad_f)),bad_e=sum(map(len,bad_e)))
        history.append(row)
        if rep%4==0 or clean:print("guard",rep,row,flush=True)
        if clean and not len(hits):
            if not torch.isfinite(xyz).all():raise ValueError("Non-finite pose")
            return cur.cpu().numpy(),xyz[::steps].cpu().numpy(),history
        if local:
            if len(hits):lower_radii(budget,cur,active,hits,rate,.71 if rep<9 else .4)
            if rep>=8 and rep%3==2:restrict(cur,budget,(bad_f,bad_e),steps,.89)
        elif len(hits) and rep<8:
            lower_radii(budget,cur-origin,active,hits,rate,.71)
        if not local and rep>=8 and rep%2==0:
            change=cur-origin
            retreat(change,budget,faces,(bad_f,bad_e),hits,rep)
            cur=origin+change
        if drift>.27:feet(cur,field,base,xyz,steps)
        if local or rep<8 or rep%2:
            project_shape(cur,field,base,w,x,xyz,bad_f,bad_e)
        cur=clip(cur)
        for _ in range(24 if local else 36):
            offset=(a@cur[...,None])[...,0]
            second=acc(offset)
            force=-.15*acc(second-bound(second,.545))
            if bad_f or bad_e or len(hits):
                force+=metric(model,b,b,b+offset,live,False)
                cur+=bound(metric(model,x,reference,x+cur,live,True),.08)
            cur=clip(cur+bound(local(force),.1))
    raise ValueError(f"Unresolved deformation {history[-1]}")