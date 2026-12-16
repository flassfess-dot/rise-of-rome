"""Fit one smooth cyclic shape field to the existing skeleton, with fixed inside axillae."""
import numpy as np
import torch
from scipy.spatial import cKDTree

from refine_contact import detect
from refine_contours import Silhouettes,gpu
from refine_impact import sweep
from refine_silhouette_fit import metric,bound,length
from refine_subframe import affine

def shoulder(sk,base,mesh):
    is_arm=np.array([k.startswith(("UpperArm","Forearm","Hand","Clavicle")) for k in sk.names])
    side=(is_arm[sk.ids]*sk.weights).sum(1)>.55
    # Preserve the actual inside faces of the open axilla through a narrow band.
    dist=np.full(len(side),np.inf)
    for p in base.cpu().numpy():
        selection=(p[:,2]>(1.20-.06)/.011)&(p[:,2]<(1.20+.06)/.011)
        for mask in (side,~side):
            ids=np.flatnonzero(mask&selection)
            tree=cKDTree(p[(~mask)&selection])
            dist[ids]=np.minimum(dist[ids],tree.query(p[ids],distance_upper_bound=5.)[0])
    tight=dist<2.8
    ring=mesh.faces[tight[mesh.faces].any(1)].ravel()
    dist[ring]=0.
    return gpu(4.*np.clip((dist-2.8)/2.,0,1))


def lower_radii(budget,q,faces,pairs,samples,factor):
    if not len(pairs):return
    t,first,second=pairs.T
    i=faces[torch.stack([first,second],1)].reshape(-1).long()
    t=t.repeat_interleave(6)
    for key in ((t//samples),(t+samples-1)//samples):
        key=key%len(q)
        d=length(q[key,i])
        budget[key,i]=torch.minimum(budget[key,i],factor*d)


def clamp_step(q,a,budget,scale):
    # Limit vertical support only. Tangential changes reconstruct a sole's outline.
    q=bound(q,budget)
    vertical=a[:,:,2]
    dz=(vertical*q).sum(2,keepdim=True)
    shift=dz-dz.clamp(-scale,scale)
    return bound(q-shift*vertical/(vertical**2).sum(2,keepdim=True).clamp_min(.01),budget)



def signal(mesh):
    n=len(mesh.vertices)
    e=mesh.edges_unique
    v=mesh.vertices
    weights=1./np.linalg.norm(v[e[:,0]]-v[e[:,1]],axis=1).clip(.48,2.)
    a,b=np.vstack((e,e[:,::-1])).T
    values=np.tile(weights,2)
    values/=np.bincount(a,values)[a]
    m=torch.sparse_coo_tensor(gpu(np.array([a,b]),torch.long),gpu(values),size=(n,n)).coalesce()
    def blur(p):
        return torch.sparse.mm(m,p.transpose(0,1).reshape(n,-1)).reshape(n,-1,3).transpose(0,1)
    return blur


def prepare(model,sk,mesh):
    field=affine(sk,1)
    a=field[...,:3].contiguous()
    x=gpu(mesh.vertices)
    base=((a@x[None,:,:,None])[...,0]+field[...,3]).contiguous()
    cap=torch.full((len(x),),4.5,device=x.device)
    if "SkirtBack.R" in sk.names:cap=torch.minimum(cap,shoulder(sk,base,mesh))
    if "Pelvis" in sk.names:cap[:]=8.
    if "Crook" in sk.names:cap[:]=6.
    bad=mesh.faces[mesh.area_faces<.002].ravel()
    if len(bad):cap[gpu(np.unique(bad),torch.long)]=0.
    return a,x,base,cap


def acc(q):
    return q.roll(-1,0)+q.roll(1,0)-2.*q

@torch.no_grad()
def relax(seq,mesh,sk,angle,steps=600):
    model=Silhouettes(seq,angle,mesh)
    a,x,base,cap=prepare(model,sk,mesh)
    top=a.transpose(-1,-2)
    rest=x.expand_as(base).contiguous()
    budget=cap[None,:,None].expand(*base.shape[:2],1).contiguous()
    live=(cap>0).int()
    cur=torch.zeros_like(base)
    reference=model.faces
    blur=signal(mesh)
    def pose(q):return (base+(a@q[...,None])[...,0]).contiguous()
    def local(q):return (top@q[...,None])[...,0]

    h=base[:,:,2:3]-base[:,:,2:3].amin(1,keepdim=True)
    zlim=.24+.8*h
    def limit(q):return clamp_step(q,a,budget,zlim)
    priority=None
    for i in range(steps+1):
        frac=i/steps
        p=pose(cur)
        if i%10==0 or i==steps:
            if i>0 and i%50==0:
                steps_at=4
                hits=gpu(sweep(model.k,mesh,sk,cur.cpu().numpy(),steps_at,keywise=True),torch.long)
            else:
                steps_at=1
                hits=detect(model.k,p,reference)
            if len(hits):
                if not i:raise ValueError("Check pilot before fitting")
                lower_radii(budget,cur,reference,hits,steps_at,.73)
                cur=limit(cur)
                p=pose(cur)
        fine=max(0.,min(4.,(frac-.2)*5.))
        g,s=model.forces(p,limit=3.0-2.*frac,fine=fine,per_view=True,priority=priority)
        priority=(1.+((.991-s)*1500.).clamp(0,15.)*max(0.,2*frac-1.)).contiguous()
        if i%100==0 or i==steps:
            print("contours",i,float(s.mean()),float(s.min()),int((s>=.99).sum()),len(hits),flush=True)
        if i==steps:break
        g=local(g)
        u=max(0.,1.-frac/.79)
        if u>0:
            g+=.21*u*acc(g)
            for _ in range(1+int(5*u)):g+=.68*u*(blur(g)-g)
        step=.067*(1.-frac)**1.85+.00032
        cur=cur-step*g/length(g).clamp_min(.0025+.004*u)
        cur+=.142*(1.-frac)**1.8*acc(cur)
        cur+=bound(metric(model,x,rest,x+cur,live,True,.035*(1.-frac)**2),.12)
        posed=pose(cur)
        d=acc(posed-base)
        shift=metric(model,base,base,posed,live,False)-.155*acc(d-bound(d,.525))
        cur+=bound(local(shift),.12)
        cur=limit(cur)
        if i>steps*.63:
            for _ in range(2 if i>steps*.91 else 1):
                posed=pose(cur)
                d=acc(posed-base)
                cur+=bound(metric(model,x,rest,x+cur,live,True,.00005),.06)
                cur+=bound(local(metric(model,base,base,posed,live,False)-.165*acc(d-bound(d,.54))),.06)
                cur=limit(cur)
    return cur.cpu().numpy(),budget.cpu().numpy(),model