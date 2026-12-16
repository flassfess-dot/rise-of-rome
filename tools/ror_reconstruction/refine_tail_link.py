"""Adapt the original connections to the narrower path visible between the horse and cart."""
import numpy as np
import torch

from refine_cart_views import project,gpu
from refine_contact import detect
from refine_pitch_fit import evaluate
from refine_tail_fit import Target


def start():
    return np.array([[27.,46.,46.4],[31.,36.,46.5],[22.,25.,49.],[19.,22.,60.],
                     [17.,16.,76.],[16.,6.,94.],[19.,2.,101.],[25.6,-8.13,102.]])


def links(raw,rings):
    """Keep both original end sections and end caps, including the moving sockets."""
    signs=raw.new_tensor([-1.,1.])[:,None]
    at=gpu(start())
    shift=raw[:,:,:3]
    control=torch.cat([at[:1].expand(2,-1,-1),at[1:-1]+shift,at[-1:].expand(2,-1,-1)],1)
    control=control*torch.stack([signs,torch.ones_like(signs),torch.ones_like(signs)],2)
    radius=(raw[:,:,3]+raw.new_tensor([2.10,1.66,1.60,1.50,1.50,1.45])).clamp(1.03,2.52)
    t=torch.nn.functional.normalize(control[:,2:]-control[:,:-2],dim=2)
    axis=raw.new_tensor([1.,0.,0.]).expand_as(t)
    a=torch.nn.functional.normalize(torch.linalg.cross(t,axis),dim=2)
    b=torch.linalg.cross(t,a)
    theta=torch.arange(12,device=raw.device)[:,None]*(2.*torch.pi/12.)
    cross=a[:,:,None]*torch.cos(theta)+b[:,:,None]*torch.sin(theta)
    inner=control[:,1:-1,None]+radius[:,:,None,None]*cross
    return torch.cat([rings[:,:12],inner.reshape(2,-1,3),rings[:,84:]],1),radius


def optimize_links(k,v,f,tag,field,q,w,cams,rgba,errors,steps,log):
    ids=np.flatnonzero(tag=="Hitch")
    if len(ids)!=196 or not np.array_equal(ids,ids.min()+np.arange(196)):
        raise ValueError("Check original shafts")
    flags=(tag=="Hitch")[f]
    if np.any(flags.all(1)!=flags.any(1)):raise ValueError("Coupling shares a face")
    is_link=flags[:,0]
    h=f[is_link]-ids[0]
    # The compact foreground is at the end of a temporary vertex list.
    p=evaluate(field,v,w,q)
    before=p[:,ids].contiguous()
    guide=Target(k,p,h,f[~is_link],v,rgba,cams)
    rings=v[ids].view(2,98,3)
    a=field[:,ids,:,:3]
    raw=torch.zeros((2,6,4),device=q.device,requires_grad=True)
    opt=torch.optim.Adam([raw],lr=.08,betas=(.84,.975))
    priority=torch.ones_like(errors,dtype=torch.float32)
    # Only compact the contact test. The complete scene is used for visibility.
    lo,hi=p.amin(0),p.amax(0)
    inside=((lo<gpu([47.,55.,116.]))&(hi>gpu([-47.,-19.,33.]))).all(1)
    part=(~is_link)&inside[f].any(1).cpu().numpy()
    selected,back=np.unique(f[part],return_inverse=True)
    tri=gpu(np.vstack([back.reshape(-1,3),h+len(selected)]),torch.int32)
    fixed=p[:,selected].contiguous()
    best=None
    valid=raw.detach().clone()
    for i in range(steps+1):
        frac=i/steps
        opt.param_groups[0]["lr"]=.092*(1-frac)**1.05+.002
        opt.zero_grad()
        new,radius=links(raw,rings)
        delta=(new-rings).view(-1,3)
        x=before+(a@delta[None,:,:,None])[...,0]
        grad,err=guide.pressure(x,min(.25+frac*3.,3.45),priority)
        gain=errors-err
        priority=.73*priority+.27*(1.+((4.-gain.float())*.4).clamp(0,20))
        hits=detect(k,torch.cat([fixed,x.detach()],1),tri)
        moving=hits[:,1:]>=part.sum()
        if moving.any():
            if not i:raise ValueError("Contact in seed")
            touched=h[(hits[:,1:][moving]-part.sum()).cpu().numpy()]
            handles=np.unique(touched.ravel())
            failed=np.zeros((2,6),bool)
            for value in handles:
                j=(value%98)//12-1
                failed[value//98,max(0,j-1):min(j+2,6)]=True
            with torch.no_grad():
                raw[failed]=.72*valid[failed]
                for label in ("exp_avg","exp_avg_sq"):
                    opt.state[raw][label][failed]=0.
            continue
        valid=raw.detach().clone()
        merit=int(gain.sum())-18*int((-gain).relu().sum())-32*int((gain<0).sum())
        if best is None or merit>best[0]:
            best=(merit,delta.detach().clone(),i,valid.cpu().numpy(),int(gain.sum()),int((gain<0).sum()),int(gain.min()))
        if i%50==0:log("shaft",i,"gain",int(gain.sum()),"worse",int((gain<0).sum()),"min",int(gain.min()))
        if i==steps:break
        diff=raw[:,1:]-raw[:,:-1]
        loss=(grad.detach()*x).sum()+2.3*raw.square().sum()+2.8*diff.square().sum()
        loss=loss+4.4*(raw[0]-raw[1]).square().sum()+22.*(radius-1.42).square().sum()
        loss.backward()
        opt.step()
        with torch.no_grad():
            raw[:,:,:3].clamp_(-4.5,4.5)
            raw[:,:,3].clamp_(-.76,.36)
    log("selected",best[2],*best[4:])
    result=q.clone()
    result[:,ids]+=best[1]
    return result,best[3]