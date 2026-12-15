"""Fit a foreleg to volumetric observations, then resolve contacts at interpolated times."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import torch

from refine_contact import Contact,detect
from refine_contours import Kernels,Silhouettes,gpu
from refine_fold import replay
from refine_islands import subset
from refine_subframe import subposes


def envelope(n,mean,width):
    dt=(np.arange(n)-mean+n/2)%n-n/2
    return .5+.5*np.cos(np.minimum(1.,np.abs(dt)/width)*np.pi)


def initial(n):
    """First separate the knee. Recover the missing extension over successive iterations."""
    motion=envelope(n,5.55,10.7)*7.15
    values=np.zeros((n,9,3))
    values[:,1:4]=motion[:,None,None]*np.array([1.,1.,.70])[None,:,None]*[.3,-.7,-.64]
    values[:,3,2]*=envelope(n,6.5,5.5)
    values[:,1:3,2]*=envelope(n,6.5,9.5)[:,None]
    values[:,0]=envelope(n,6.5,7.)[:,None]*[-1.85,1.58,.27]
    return gpu(values)


def difference(x):
    return x.roll(-1,0)+x.roll(1,0)-2*x


class Neighbourhood:
    def __init__(self,mesh,ids):
        v=gpu(mesh.vertices)
        f=gpu(mesh.faces,torch.long)
        self.faces=f[torch.isin(f,ids).any(1)]
        e=gpu(mesh.edges_unique,torch.long)
        self.i,self.j=e[torch.isin(e,ids).any(1)].T
        self.length=(v[self.i]-v[self.j]).norm(dim=1)
        self.area=self.normals(v[None]).norm(dim=2)

    def normals(self,x):
        i,j,h=self.faces.T
        return torch.linalg.cross(x[:,j]-x[:,i],x[:,h]-x[:,i])

    def relative(self,x):
        return self.normals(x)/self.area[:,:,None]

    def strain(self,x):
        ratio=(x[:,self.i]-x[:,self.j]).norm(dim=2)/self.length
        normal=self.relative(x)
        align=(normal.roll(1,0)*normal).sum(2)
        return ratio,align


def optimize_step(opt,positions,grad,loss):
    if not torch.isfinite(loss.detach()):raise ValueError("Nonfinite pose objective")
    opt.zero_grad(set_to_none=True)
    torch.autograd.backward((positions,loss),(grad,torch.ones_like(loss)))
    opt.step()


def extend(problem,mesh,model,faces,bins,goal,tick):
    n=len(goal)
    mat=gpu(bins/bins.sum(1,keepdims=True))
    gate=gpu(.5+.5*np.cos(np.clip((np.abs((np.arange(n)-6+n/2)%n-n/2)-4.)/4.,0.,1.)*np.pi))
    importance=gpu([1.,.55,.37,.22,.11,.015])[None,:,None]
    contact=Contact(SimpleNamespace(k=model.k,faces=faces))
    # The last control is the compensating child. Hold it in world space at the keys.
    active=torch.where(problem.w[:,:-1].sum(1)>.0005)[0]
    patch=Neighbourhood(mesh,active)
    delta=initial(n)
    rot=torch.zeros_like(delta)
    x0=problem.keys(delta,rot)
    previous=patch.relative(x0)
    start=mat@x0
    delta.requires_grad_()
    rot.requires_grad_()
    opt=torch.optim.Adam([dict(params=[delta]),dict(params=[rot])],lr=.19)
    for it in range(901):
        frac=it/900.
        ramp=min(it/280.,1.)
        opt.param_groups[0]['lr']=.235*(1.-.98*frac**1.5)
        opt.param_groups[1]['lr']=.012*(1.-.98*frac**1.5)
        x=problem.keys(delta,rot)
        norm=patch.relative(x)
        signed=(norm*previous).sum(2)/previous.norm(dim=2).clamp_min(.005)
        if it%3==0:
            contact.refresh(x.detach().contiguous())
            previous=norm.detach()
        grad,score=model.forces(x.detach().contiguous(),limit=3.,fine=.45+frac,per_view=True)
        ratio,align=patch.strain(x)
        error=(mat@x-(1-ramp)*start-ramp*goal)*gate[:,None,None]
        guide=(error.square()*importance).sum()
        loss=(guide*(10.*(1.-frac)**1.4+.22)+.004*delta.square().sum()
              +.11*difference(delta).square().sum()+.026*difference(x[:,active]).square().sum()
              +.28*torch.log(ratio).square().sum()+10.*((.60-ratio).relu().square()+(ratio-1.6).relu().square()).sum()
              +70.*(.12-align).relu().square().sum()+67.*contact.loss(x)
              +5.*difference(rot).square().sum()+.85*rot.square().sum()+90.*(.19-signed).relu().square().sum())
        optimize_step(opt,x,grad,loss)
        with torch.no_grad():
            delta[:,-1]=0
            rot[:,-1]=0
        if it%150==0:tick(("extension",it,contact.total,float(score.mean()),float(score.min())))
    return delta.detach(),rot.detach()


def separate(problem,patch,model,faces,feet,target,delta,rot,tick,strict=False):
    """Refine the local rotations and offsets using exact 16-way forward kinematics."""
    contact=Contact(SimpleNamespace(k=model.k,faces=faces))
    act=problem.act
    x0=problem.keys(delta,rot)
    delta.requires_grad_()
    rot.requires_grad_()
    opt=torch.optim.Adam([dict(params=[delta]),dict(params=[rot])],lr=.04)
    best=None
    steps=210 if strict else 360
    for it in range(steps+1):
        frac=it/steps
        opt.param_groups[0]['lr']=(.019 if strict else .073)*(1.-.974*frac)
        opt.param_groups[1]['lr']=(.0016 if strict else .006)*(1.-.974*frac)
        full=problem.dense(delta,rot)
        x=full[::16]
        if it%2==0:
            fine=1.45+.35*frac if strict else 1.5+1.6*frac
            grad,score=model.forces(x.detach().contiguous(),limit=3.,fine=fine,per_view=True)
        if it%6==0:
            contact.refresh(full.detach())
            previous=patch.relative(full.detach())
            measure=(previous*previous.roll(-1,0)).sum(2)
            if not (measure<=0).any():
                merit=float(score.mean()+.04*score.min())-(.001 if strict else .00005)*contact.total
                if strict:merit+=.015*float(previous.norm(dim=-1).clamp_max(.12).min())
                if best is None or merit>best[0]:
                    best=merit,it,delta.detach().clone(),rot.detach().clone()
            if it%60==0:tick(("substeps",it,contact.total,int((measure<=0).sum()),float(score.mean())))
        mid=full[8::16,act]-.5*(x[:,act]+x[:,act].roll(-1,0))
        ratio,align=patch.strain(full[::4])
        norm=patch.relative(full if strict else full[::4])
        refnorm=previous if strict else previous[::4]
        signed=(norm*refnorm).sum(2)/refnorm.norm(dim=2).clamp_min(.005)
        area=55.*(.145-signed).relu().square() if strict else 30.*(.21-signed).relu().square()
        loss=((65. if strict else 100.)*contact.loss(full)+.002*delta.square().sum()
              +.018*difference(x[:,act]).square().sum()+.32*mid.square().sum()+.07*torch.log(ratio).square().sum()
              +3.*((.53-ratio).relu().square()+(ratio-1.6).relu().square()).sum()
              +(15. if strict else 10.)*(.12-align).relu().square().sum()+area.sum()
              +.008*(x[:,act]-x0[:,act]).square().sum()+1.3*(x[:,feet,2].amin(1)-target).square().sum())
        optimize_step(opt,x,grad,loss)
    if best is None:raise ValueError("No consistent orientation")
    return best[2:]


def condition(mesh,skin,tick):
    """Redistribute influences around compressed faces with all rest positions fixed."""
    k=Kernels()
    v=gpu(mesh.vertices)
    f=gpu(mesh.faces,torch.long)
    e=gpu(mesh.edges_unique,torch.long)
    base=replay(v,skin)
    contact=Contact(SimpleNamespace(k=k,faces=f.int()))
    hits=contact.refresh(base)
    def normals(x,f):
        i,j,h=f.T
        return torch.linalg.cross(x[:,j]-x[:,i],x[:,h]-x[:,i])
    initial=normals(base,f).norm(dim=2)/normals(v[None],f).norm(dim=2)
    thin=f[initial.amin(0)<.24].flatten()
    ids=torch.unique(torch.cat([thin,f[hits[:,1:]].flatten()]))
    tick(("fragile",len(ids),len(hits),float(initial.min())))
    del initial
    if not len(ids):return skin
    tf=f[torch.isin(f,ids).any(1)]
    a,b=e[torch.isin(e,ids).any(1)].T
    length=(v[a]-v[b]).norm(dim=1)
    area=normals(v[None],tf).norm(dim=2)
    rot,trans=subposes(skin,16)
    j=gpu(skin.ids,torch.long)[ids]
    ref=gpu(skin.weights)[ids]
    pos=(gpu(rot)[:,j]@(v[ids,None]-gpu(skin.joints)[j])[None,...,None])[...,0]+gpu(trans)[:,j]
    local=pos-base[:,ids,None]
    delta=torch.zeros_like(ref,requires_grad=True)
    optimizer=torch.optim.Adam([delta],lr=.00067)
    best=None
    for it in range(241):
        w=(ref+delta).clamp_min(.000001)
        w=w/w.sum(1,keepdim=True)
        adj=((w-ref)[None,:,:,None]*local).sum(2)
        x=base.index_copy(1,ids,base[:,ids]+adj)
        n=normals(x,tf)/area[:,:,None]
        size=n.norm(dim=2)
        alignment=(n*n.roll(1,0)).sum(2)
        if it%6==0:
            with torch.no_grad():
                contact.refresh(x.detach())
                num=int((alignment<=0).sum())
                key=(contact.total+num,-min(.15,float(size.min())),float(adj.square().sum()))
                if best is None or key<best[0]:best=key,w.detach().clone(),it
                if it%30==0:tick((it,contact.total,num,float(size.min()),float(adj.norm(dim=2).max()),float((w-ref).abs().max())))
        ratio=(x[:,a]-x[:,b]).norm(dim=2)/length
        loss=50.*contact.loss(x)+.003*adj.square().sum()+.9*(w-ref).square().sum()
        loss+=38.*(.195-size).relu().square().sum()+50.*(.016-alignment).relu().square().sum()
        loss+=.003*torch.log(ratio).square().sum()+2.*((.36-ratio).relu().square()+(ratio-1.95).relu().square()).sum()
        loss+=.8*(adj.norm(dim=2)-.36).relu().square().sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.param_groups[0]['lr']=.00068*(1.-.96*it/240.)
        optimizer.step()
    key,w,it=best
    output=replace(skin,weights=skin.weights.copy())
    output.weights[ids.cpu().numpy()]=w.cpu().numpy()
    tick(('selected',key,it))
    return output


def fit(cache,key,seq,angle,mesh,problem,remove,bins,goals,target,tick):
    main=~np.isin(mesh.faces[:,0],np.concatenate(remove))
    faces=gpu(mesh.faces[main],torch.int32)
    model=Silhouettes(seq,angle,mesh)
    delta,rot=extend(problem,mesh,model,faces,bins,gpu(goals),tick)
    patch=Neighbourhood(mesh,problem.act)
    for strict in (False,True):
        delta,rot=separate(problem,patch,model,faces,gpu(bins[0],torch.bool),gpu(target),delta,rot,tick,strict)
    base,rig=subset(mesh,problem.export(delta,rot),remove)
    fixed=condition(base,rig,tick)
    new=replay(gpu(base.vertices),fixed)
    if len(detect(model.k,new,gpu(base.faces,torch.int32))):raise ValueError("Contacts remain")
    cache.parent.mkdir(parents=True,exist_ok=True)
    with cache.open("xb") as stream:
        np.savez_compressed(stream,source=key,centers=problem.centers,goals=goals,target=target,
                            weights=fixed.weights,delta=delta.cpu().numpy(),rot=rot.cpu().numpy())