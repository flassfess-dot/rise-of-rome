"""Refine a correction without changing a skeleton or the approved motion."""
import numpy as np
import torch

from refine_contact import detect
from refine_contours import gpu
from refine_impact import sweep
from refine_pilot_fit import acc,prepare,bound,length,metric,signal,clamp_step,lower_radii
from refine_pilot_robe import paired,locked


@torch.no_grad()
def polish(model,mesh,sk,prior,steps,radius,*,focus=False):
    a,x,b,cap=prepare(model,sk,mesh)
    rest=x.expand_as(b).contiguous()
    h=b[:,:,2:3]-b[:,:,2:3].amin(1,keepdim=True)
    zlim=.245+.8*h
    base=gpu(prior)
    cur=base.clone()
    budget=torch.full_like(cur[:,:,:1],float(radius))
    full=cap[None,:,None]
    live=(cap>0).int()
    def clip(q):return base+bound(clamp_step(q,a,full,zlim)-base,budget)
    def pose(q):return (b+(a@q[...,None])[...,0]).contiguous()
    def local(q):return (a.transpose(-1,-2)@q[...,None])[...,0]
    blur=signal(mesh)
    priority=None
    for i in range(steps+1):
        frac=i/steps
        if i and i%15==0:
            samples=4 if i%60==0 else 1
            if samples==1:hits=detect(model.k,pose(cur),model.faces)
            else:hits=gpu(sweep(model.k,mesh,sk,cur.cpu().numpy(),samples,keywise=True),torch.long)
            lower_radii(budget,cur-base,model.faces,hits,samples,.65)
            cur=clip(cur)
        p=pose(cur)
        grad,s=model.forces(p,limit=2.,fine=(2.65+1.35*(1.-(1.-frac)**1.85) if focus else 1.1+2.9*(1.-(1.-frac)**1.85)),per_view=True,priority=priority)
        if not i:
            origin=s.clone()
            aim=torch.maximum(origin-.0006,torch.full_like(s,.99065)) if focus else torch.maximum(origin-.0005,torch.full_like(s,.991))
            priority=torch.ones_like(s)
        priority=.73*priority+.27*(1.+((aim-s)*3500.).clamp(0,22.)+(((.99065-s)*44000.).clamp(0,90.) if focus else 0))
        if i%100==0 or i==steps:
            print(i,round(s.mean().item(),7),round(s.min().item(),6),int((s>=.99).sum()),float(length(acc(p-b)).max()),float(length(cur-base).max()),flush=True)
        if i==steps:break
        g=local(grad)
        u=max(0.,1-frac/(.25 if focus else .61))
        if u>0:
            g+=.195*u*acc(g)
            for _ in range(1+int(4*u)):g+=.66*u*(blur(g)-g)
        step=(.011 if focus else .036)*(1-frac)**1.75+.00016
        cur=clip(cur-step*g/length(g).clamp_min(.0025))
        cur+=.10*(1-frac)**1.9*acc(cur-base)
        for j in range(2 if i<.84*steps else 3):
            offset=pose(cur)-b
            d=acc(offset)
            force=metric(model,b,b,b+offset,live,False)-.153*acc(d-bound(d,.57))
            cur+=bound(metric(model,x,rest,x+cur,live,True),.08)
            cur=clip(cur+bound(local(force),.08))
        smooth=(.038 if focus else .095)*(1-frac)**2
        if smooth>0:
            diff=cur-base
            cur=clip(cur+smooth*(blur(diff)-diff))
    return cur.cpu().numpy(),budget.cpu().numpy()



class Fabric:
    """Limit the largest principal stretch over the visible outer robe."""
    def __init__(self,mesh,sk,uv,tri):
        x,_,z=(mesh.vertices[mesh.faces].mean(1)*.011).T
        u,v=uv[tri].mean(1).T
        use=(z>.18)&(z<.74)&(x>-.315)&(u>.50)&(v<.89)
        faces=mesh.faces[use]
        self.f=gpu(faces,torch.long)
        a,b,c=mesh.vertices[faces].transpose(1,0,2)
        ref=np.stack((b-a,c-a),axis=2)
        # Express a unit tangent in a triangle's two rest edges. QR avoids
        # the singular third direction of an embedded triangle.
        r=np.linalg.qr(ref,mode="reduced")[1]
        self.inv=gpu(np.linalg.inv(r))
        self.pair=[gpu(j,torch.long) for j in paired(sk,mesh)]

    def adjust(self,p,limit):
        i,j,k=self.f.T
        edge=torch.stack([p[:,j]-p[:,i],p[:,k]-p[:,i]],dim=-1)
        principal=edge@self.inv
        M=principal.transpose(-1,-2)@principal
        a=M[:,:,0,0]
        b=M[:,:,1,1]
        c=M[:,:,0,1]
        top=.5*(a+b+((a-b).square()+4*c.square()).sqrt())
        t,f=torch.where(top>limit**2)
        shift=torch.zeros_like(p)
        if not len(t):return shift
        angle=.5*torch.atan2(2*c[t,f],a[t,f]-b[t,f])
        direction=torch.stack([angle.cos(),angle.sin()],1)
        w=(self.inv[f]@direction[:,:,None])[...,0]
        grad=torch.cat([-w.sum(1,keepdim=True),w],1)
        ray=(principal[t,f]@direction[:,:,None])[...,0]
        change=ray*(limit/top[t,f].sqrt()-1.)[:,None]
        delta=grad[:,:,None]*(change/grad.square().sum(1,keepdim=True))[:,None,:]
        count=torch.zeros_like(p[:,:,:1])
        ids=self.f[f]
        shift.index_put_((t[:,None],ids),delta,accumulate=True)
        count.index_put_((t[:,None],ids),torch.ones_like(delta[:,:,:1]),accumulate=True)
        return shift/count.clamp_min(1)

    def transfer(self,q,strength):
        i,j=self.pair
        offset=(q[:,i]-q[:,j])*(strength*.5)
        q[:,i]-=offset
        q[:,j]+=offset
        return q


@torch.no_grad()
def improve(model,m,s,tri,uv,prior,steps):
    a,x,b,cap=prepare(model,s,m)
    rest=x.expand_as(b).contiguous()
    h=b[:,:,2:3]-b[:,:,2:3].amin(1,keepdim=True)
    zlim=.244+.8*h
    base=gpu(prior)
    cur=base.clone()
    budget=torch.full_like(cur[:,:,:1],4.)
    staff,feet=locked(s,m)
    budget[:,gpu(staff,torch.bool)]=0.
    budget[:,gpu(feet,torch.bool)]=.5
    cap[cap==6.]=10.
    full=cap[None,:,None]
    live=(budget[0,:,0]>0).int()
    def clip(q):return base+bound(clamp_step(q,a,full,zlim)-base,budget)
    def pose(q):return (b+(a@q[...,None])[...,0]).contiguous()
    def local(q):return (a.transpose(-1,-2)@q[...,None])[...,0]
    blur=signal(m)
    fabric=Fabric(m,s,uv,tri)
    priority=None
    for i in range(steps+1):
        frac=i/steps
        if i and i%15==0:
            samples=4 if i%60==0 else 1
            if samples==1:hits=detect(model.k,pose(cur),model.faces)
            else:hits=gpu(sweep(model.k,m,s,cur.cpu().numpy(),samples,keywise=True),torch.long)
            lower_radii(budget,cur-base,model.faces,hits,samples,.72)
            cur=clip(cur)
        p=pose(cur)
        grad,score=model.forces(p,limit=3.,fine=.6+3.4*(1.-(1.-frac)**1.85),per_view=True,priority=priority)
        if i%100==0 or i==steps:
            print(i,round(score.mean().item(),7),round(score.min().item(),6),int((score>=.99).sum()),float(length(acc(p-b)).max()),float(length(cur-base).max()),flush=True)
        if i==steps:break
        g=local(grad)
        u=max(0.,1-frac/.69)
        if u>0:
            g+=.195*u*acc(g)
            for _ in range(1+int(4*u)):g+=.66*u*(blur(g)-g)
        g=fabric.transfer(g,.86*(1.-frac)**1.2)
        step=.043*(1-frac)**1.75+.00016
        cur=clip(cur-step*g/length(g).clamp_min(.0025))
        cur+=.10*(1-frac)**1.9*acc(cur-base)
        for j in range(2 if i<.84*steps else 3):
            offset=pose(cur)-b
            d=acc(offset)
            force=metric(model,b,b,b+offset,live,False)-.153*acc(d-bound(d,.57))
            if j==0:
                v=fabric.adjust(b+offset,1.43)
                force+=.72*v
            cur+=bound(metric(model,x,rest,x+cur,live,True),.08)
            cur=clip(cur+bound(local(force),.08))
        smooth=.095*(1-frac)**2
        if smooth>0:
            diff=cur-base
            cur=clip(cur+smooth*(blur(diff)-diff))
    return cur.cpu().numpy(),budget.cpu().numpy()