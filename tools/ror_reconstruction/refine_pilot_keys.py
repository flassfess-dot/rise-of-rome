"""Concentrate updates on poses with at least one failing direction."""
from refine_pilot_fit import acc,prepare,bound,length,metric,clamp_step
from refine_guard_correct import triangle_ratios
from refine_contours import gpu
from refine_contact import detect
from refine_impact import at_times,transforms
import numpy as np
import torch


@torch.no_grad()
def keyfit(model,mesh,sk,prior,threshold=.9902,steps=380,*,strict=True):
    a,x,b,cap=prepare(model,sk,mesh)
    base=gpu(prior).clone()
    poses=(b+(a@base[...,None])[...,0]).contiguous()
    _,scores=model.forces(poses,per_view=True)
    t=torch.where(scores.amin(1)<threshold)[0]
    if not len(t):return prior,np.zeros((*prior.shape[:2],1),np.float32)
    print("editing",t.tolist(),flush=True)
    radius,rate,gain,pad=(.23,.003,220000.,.0002) if strict else (.32,.004,130000.,.00035)
    mat=a[t].contiguous()
    ref=b[t].contiguous()
    seed=base[t].contiguous()
    rest=x.expand_as(seed).contiguous()
    def pose(q):return (ref+(mat@q[...,None])[...,0]).contiguous()
    def local(q):return (mat.transpose(-1,-2)@q[...,None])[...,0]
    radii=torch.full_like(seed[:,:,:1],radius)
    support=.244+.8*(ref[:,:,2:3]-ref[:,:,2:3].amin(1,keepdim=True))
    live=(cap>0).int()
    def clip(q):return seed+bound(clamp_step(q,mat,cap[None,:,None],support)-seed,radii)
    other=poses-b
    last=other[(t-1)%len(base)]+other[(t+1)%len(base)]
    def total(s):
        delta=(threshold-s).relu()
        return delta.max(1).values+delta.sum(1)*.52-s.mean(1)*.004
    sdf=model.sdf[t].contiguous()
    best,cur=seed.clone(),seed.clone()
    merit=total(scores[t])
    prio=torch.ones_like(scores[t])
    s=scores[t]
    faces=model.faces.long()
    edges=model.edges[:,:2].long()
    samples=16
    times=np.unique((t.cpu().numpy()[:,None]*samples+np.arange(1-samples,samples))%(len(base)*samples))
    field=transforms(gpu(at_times(sk,times,samples)),gpu(sk.ids,torch.long),gpu(sk.weights))
    y=((field[...,:3]@x[None,:,:,None])[...,0]+field[...,3]).contiguous()
    ids=gpu(times//samples,torch.long)
    u=gpu((times%samples)/samples)[:,None,None]
    def risk(q):
        bad=torch.zeros((len(base),len(x)),dtype=torch.bool,device=x.device)
        trial=base.clone()
        trial[t]=q
        off=torch.lerp(trial[ids],trial[(ids+1)%len(base)],u)
        screen=(y+(field[...,:3]@off[...,None])[...,0]).contiguous()
        r,e=triangle_ratios(y,screen,faces,edges)
        def select(index,hit):
            when,j=torch.where(hit)
            if len(j):
                for shift in (0,1):bad[(ids[when,None]+shift)%len(base),index[j]]=True
        select(faces,r<.433)
        select(edges,(e<.703)|(e>1.297))
        hits=detect(model.k,screen,model.faces)
        if len(hits):
            for shift in (0,1):bad[(ids[hits[:,0],None]+shift)%len(base),faces[hits[:,1:]].reshape(-1,6)]=True
        d=length(acc((a@trial[...,None])[...,0]))[...,0]>.63
        bad|=d|d.roll(1,0)|d.roll(-1,0)
        r,e=triangle_ratios(rest,x+q,faces,edges)
        for hit,index in ((r<.433,faces),((e<.703)|(e>1.297),edges)):
            i,j=torch.where(hit)
            bad[t[i,None],index[j]]=True
        return bad[t]
    initial=risk(seed)
    if initial.any():print("check baseline",int(initial.sum()))
    for i in range(steps+1):
        frac=i/steps
        if not i%(5 if strict else 10):
            for j in range(7 if strict else 3):
                bad=risk(cur)
                if not bad.any():break
                scale=(.45 if j<4 else 0.) if strict else .62
                radii[bad]=torch.minimum(radii[bad],length(cur[bad]-seed[bad])*scale)
                cur=clip(cur)
        prio=.76*prio+.24*(1.+((threshold+pad-s)*gain).clamp(0,160.))
        p=pose(cur)
        g,s=model._slice(p,1.35,model.cams,sdf,3.55+.45*frac,prio.contiguous())
        valid=total(s)<merit
        if valid.any() and (not strict or not i%5):
            if strict:valid &= ~risk(cur).any(1)
            best[valid]=cur[valid]
            merit[valid]=total(s)[valid]
        if i%100==0 or i==steps:
            print("local",i,float(s.min()),int((s<.99).sum()),float(merit.max()),flush=True)
        if i==steps:break
        g=local(g)
        cur=clip(cur-(rate*(1.-frac)**1.55+.0001)*g/length(g).clamp_min(.003))
        for _ in range(2):
            p=pose(cur)
            d=last-2.*(p-ref)
            shift=metric(model,ref,ref,p,live,False)+.4*(d-bound(d,.592))
            cur+=bound(metric(model,x,rest,x+cur,live,True),.04)
            cur=clip(cur+bound(local(shift),.04))
    print('final blocked',int(risk(best).sum()))
    base[t]=best if strict else clip(best)
    budget=torch.zeros_like(base[:,:,:1])
    budget[t]=radius if strict else radii
    return base.cpu().numpy(),budget.cpu().numpy()