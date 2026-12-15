"""Fit one hull and two banks of straight, articulated oars to a synchronized sequence."""
import numpy as np
import torch

from refine_contours import Silhouettes, gpu
from refine_oars import geometry, template, assemble, sail_weights
from refine_contact import Contact
from types import SimpleNamespace
from refine_tune import quaternion_step


def smooth(x):
    return (x.roll(-1,0)+x.roll(1,0)-2*x).square().sum()


def hull_loss(mesh,v,radius,slope):
    from refine_contours import edge_faces
    i,j,k=gpu(mesh.faces,torch.long).T
    a,b=gpu(edge_faces(mesh.faces)[:,:2],torch.long).T
    edges=v[b]-v[a]
    normal=torch.linalg.cross(v[j]-v[i],v[k]-v[i])
    area=normal.norm(dim=1)
    unit=normal/area[:,None]
    length=edges.norm(dim=1)
    # Lock the freshly cut walls. Move the rest of the surface as one mesh.
    margin=radius+slope*v[:,2]-v[:,0].abs()
    mask=((margin-1.5)/5.).clamp(0,1)[:,None]

    def energy(x,change):
        delta=x[:,b]-x[:,a]-edges
        elong=((edges+delta).norm(dim=2)-length).abs()
        norm=torch.linalg.cross(x[:,j]-x[:,i],x[:,k]-x[:,i])
        signed=(unit*norm).sum(2)
        fold=(.64*area-signed).relu().square()/area.clamp_min(.04)
        return (.008*delta.square().sum()+.012*elong.square().sum()+
                .58*(elong-.18*length).relu().square().sum()+2.1*fold.sum()+
                len(x)*.0004*change.square().sum()),(signed<=0).sum()

    return mask,energy


def solve(seq,angle,body,hull,track,bind,radius,slope,steps,tick):
    poses=geometry(track,hull,radius,slope)
    sample=template()[0]
    ship,_=assemble(body,hull,bind,poses,sample)
    model=Silhouettes(seq,angle,ship)
    a0,b0,l0,d0=map(gpu,poses)
    v=gpu(body.vertices)
    r0,t0=gpu(hull[:,:,:3]),gpu(hull[:,:,3])
    s=gpu(sample)
    plane=gpu(np.column_stack((np.repeat([-1.,1.],15),np.zeros(30),np.full(30,-slope))))
    t=len(track)
    pivots,ids,weights=sail_weights(body.vertices)
    ids,weights=gpu(ids,torch.long),gpu(weights)
    mask,energy=hull_loss(body,v,radius,slope)
    contacts=Contact(SimpleNamespace(k=model.k,faces=gpu(body.faces,torch.int32)))
    rates=[]
    variables=[]

    def param(x,rate):
        v=torch.zeros_like(x,requires_grad=True)
        variables.append(v)
        rates.append(rate)
        return v

    delta=param(t0,.095)
    shape=param(v,.065)
    wind=param(torch.zeros((t,len(pivots),3),device=v.device),.145)
    turn=param(t0,.00063)
    anchor=param(a0,.12)
    hinge=param(a0,.00235)
    span=param(l0,.21)
    reveal=param(d0,.037)
    # Share all 14 elliptical sections and their partially covered profiles.
    section=param(s[::10,1:],.026)
    opt=torch.optim.Adam([dict(params=[p],lr=rate) for p,rate in zip(variables,rates)])
    history=[]
    best=None
    for it in range(steps+1):
        frac=it/steps
        for g,rate in zip(opt.param_groups,rates):
            g["lr"]=rate*(.04+.96*(1-frac)**1.35)
        r=quaternion_step(turn)@r0
        tr=t0+delta
        deform=torch.cat((torch.zeros_like(wind[:,:1]),wind),1)
        local=v+shape*mask+(deform[:,ids]*weights[None,:,:,None]).sum(2)
        body_xyz=local@r.transpose(1,2)+tr[:,None]
        # Hold the bases on the cutting plane. Extension to the real hull
        # along each shaft is performed separately.
        n=plane@r.transpose(1,2)
        points=a0+anchor
        gap=((points-tr[:,None])*n).sum(2)-radius-2.
        a=points-n*(gap/(1+slope**2))[:,:,None]
        b=quaternion_step(hinge)@b0
        length=(l0+span).clamp_min(10.)
        dry=(d0+reveal).clamp(-.08,1.10)
        profile=torch.cat((torch.zeros_like(section[:1]),section[1:])).clamp(-.43,.7).repeat_interleave(10,dim=0)
        wet=s[:,1:3]*(1+profile[:,:2])
        full=(s[:,1:3]+s[:,3:])*(1+profile[:,2:])
        blend=full-wet
        sides=wet+dry[:,:,None]*blend
        along=s[:,0]*length[:,:,None]
        oars=a[:,:,None]+torch.cat((along[:,:,:,None],sides),3)@b.transpose(-1,-2)
        xyz=torch.cat((body_xyz,oars.flatten(1,2)),1)
        grad,scores=model.forces(xyz.detach().contiguous(),limit=3.5-2.4*frac,fine=.45+2.55*frac,per_view=True)
        # Sparse control paths, independent silhouettes, no spurious bending.
        reg=(.08*anchor.square().sum()+.07*smooth(anchor)+.045*span.square().sum()+
             .042*smooth(span)+.028*reveal.square().sum()+.23*smooth(reveal)+
             22*hinge.square().sum()+8.*smooth(hinge)+.15*smooth(delta)+5500.*smooth(turn)+
             5.*section.square().sum()+33.*torch.diff(section,n=2,dim=0).square().sum())
        penalty,flips=energy(local,shape*mask)
        if it%6==0 or it==steps:
            contacts.refresh(local.detach().contiguous())
        reg=reg+penalty+.23*smooth(wind)+.012*wind.square().sum()+3.8*contacts.loss(local)
        if it%10==0 or it==steps:
            row=[it,float(scores.mean()),float(scores.min()),float(scores.amin(0).mean()),int(flips),contacts.total]
            history.append(row)
            if it%50==0 or it==steps:tick(row)
            if best is None or row[1]>best[0]:
                item=[x.detach().cpu().double().numpy() for x in (r,tr,a,b,length,dry,wet,blend,shape*mask,wind)]
                best=row[1],item
        if it==steps:break
        opt.zero_grad()
        torch.autograd.backward((xyz,reg),(grad,torch.ones_like(reg)))
        opt.step()
    r,tr,a,b,length,dry,wet,blend,change,wind=best[1]
    profile=np.column_stack((sample[:,0],wet,blend))
    profile[:10]=sample[:10]
    return np.dstack((r,tr)),(a,b,length,dry),profile,history,(change,wind)