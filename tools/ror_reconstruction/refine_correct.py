"""Smooth corrective displacements before skinning, fitted in 3D across all views."""
import numpy as np
import torch

from refine_contours import Silhouettes,edge_faces,gpu
from refine_contact import Contact
from refine_subframe import affine


def control_metadata(meta):
    """Early rigs did not record a subdivision field on unsplit surfaces."""
    return dict(split=meta.get("split"),**{k:meta[k] for k in ("options","knots","samples","selected_step")})


def schedule(period,knots,samples=1):
    """Cyclic uniform cubic B-spline at keys, LINEAR glTF interpolation elsewhere."""
    if not 4<=knots<=period or samples<1:raise ValueError("Invalid phase basis")
    t=np.arange(period)*knots/period
    i=t.astype(int)
    x=t-i
    w=np.zeros((period,knots))
    w[np.arange(period)[:,None],(i[:,None]+np.arange(-1,3))%knots]=np.column_stack(
            [(1-x)**3,4-6*x*x+3*x**3,1+3*x+3*x*x-3*x**3,x**3])/6.
    u=np.arange(samples)[None,:,None]/samples
    return (w[:,None]*(1-u)+np.roll(w,-1,0)[:,None]*u).reshape(-1,knots)


def phase_schedule(period,knots,samples=1):
    """One bounded pre-skin offset per key. LINEAR interpolation through the seam."""
    if knots!=period or not 4<=knots<=60 or samples<1:raise ValueError("Check phase counts")
    keyed=np.eye(period)
    u=np.arange(samples)[None,:,None]/samples
    return (keyed[:,None,:]*(1.-u)+np.roll(keyed,-1,0)[:,None,:]*u).reshape(-1,period)


def corrections(weights,shapes):
    return (weights@shapes.flatten(1)).reshape(len(weights),-1,3)


def poses(field,base,weights,shapes):
    delta=corrections(weights,shapes)
    return base+(field[...,:3]@delta[...,None])[...,0]


def contact_loss(active,field,base,weights,shapes):
    """Evaluate only triangle pairs close to crossing at intermediate times."""
    if active.entries is None or not len(active.entries[0]):return 0.
    t,a,b,direction=active.entries
    def select(index):
        delta=(weights[t,:,None,None]*shapes[:,index].transpose(0,1)).sum(1)
        return base[t[:,None],index]+(field[t[:,None],index,:,:3]@delta[...,None])[...,0]
    x,y=select(a),select(b)
    gap=(x*direction[:,None]).sum(2).amin(1)-(y*direction[:,None]).sum(2).amax(1)
    short=(.047-gap).relu()
    return (short*short.clamp_max(.24)).sum()


def smooth_barrier(mesh,base,strict=False):
    a,b=gpu(edge_faces(mesh.faces)[:,:2],torch.long).T
    i,j,k=gpu(mesh.faces,torch.long).T
    edge=base[:,a]-base[:,b]
    length=edge.norm(dim=-1)
    normal=torch.linalg.cross(base[:,j]-base[:,i],base[:,k]-base[:,i])
    area=normal.norm(dim=-1)
    unit=normal/area.clamp_min(.00001)[:,:,None]
    def loss(xyz,deltas):
        e=xyz[:,a]-xyz[:,b]
        strain=(e.norm(dim=2)-length).abs()
        n=torch.linalg.cross(xyz[:,j]-xyz[:,i],xyz[:,k]-xyz[:,i])
        signed=(n*unit).sum(-1)
        weak=(.64*area-signed).relu().square()/area.clamp_min(.025)
        acc=deltas.roll(-1,0)+deltas.roll(1,0)-2*deltas
        penalty=(.003*deltas.square().sum()+.010*(e-edge).square().sum()+.009*strain.square().sum()+
                 .46*(strain-.17*length).relu().square().sum()+2.45*weak.sum()+.012*acc.square().sum())
        hard=0.
        if strict:
            hard=4.*((strain-.243*length).relu().square().sum()+
                     (.50*area-signed).relu().square().div(area.clamp_min(.02)).sum())
        return penalty,(signed<=0).sum(),hard
    return loss


def solve(seq,angle,mesh,skin,tick,steps=215,knots=12,weight=1.,focus=1.,samples=16,maximum=.4,rate=.004,strict=False,anchors=None,locked=None):
    if steps<1 or samples not in (4,8,16):raise ValueError("Invalid pass")
    model=Silhouettes(seq,angle,mesh)
    active=Contact(model)
    weights=gpu(schedule(seq.period,knots,samples))
    field=affine(skin,samples)
    v=gpu(mesh.vertices)
    base=(field[...,:3]@v[None,:,:,None])[...,0]+field[...,3]
    if anchors is not None:anchors.prepare(base[::samples],model.faces)
    barrier=smooth_barrier(mesh,base[::samples],strict)
    targets=smooth_barrier(mesh,v.expand(knots,-1,-1),strict)
    shape=torch.zeros((knots,len(v),3),device=v.device,requires_grad=True)
    opt=torch.optim.Adam([shape],lr=rate)
    contact=(base[:,:,2]-base[:,:,2].amin(1,keepdim=True)).amin(0)
    cap=(.24+(maximum-.24)*(contact/4.).clamp(0,1)).expand(knots,-1).clone()
    if locked is not None:cap[:,locked]=0.
    best=None
    history=[]
    view=None
    for it in range(steps+1):
        frac=it/steps
        opt.param_groups[0]["lr"]=rate*(.014+.986*(1-frac)**1.32 if strict else .013+.987*(1-frac)**1.65)
        xyz=poses(field[::samples],base[::samples],weights[::samples],shape)
        key=xyz.detach().contiguous()
        grad,score=model.forces(key,limit=1.35,fine=(3.05+.95*(1.-(1.-frac)**1.55) if strict else 2.95+1.05*frac),per_view=True)
        if view is None:view=int(score.amin(0).argmin().item())
        if focus:
            extra,_=model.forces(key,limit=2.,fine=1.6+2.4*frac,indices=[view])
            diff=(score.median(dim=1).values-score[:,view]-.01).clamp(0,.18)
            grad+=extra*((.01+diff*25.)*focus/model.views)[:,None,None]
        if it%10==0 or it==steps:
            with torch.no_grad():
                pairs=active.refresh(poses(field,base,weights,shape).contiguous())
                if it==0 and len(pairs):raise ValueError("Dirty baseline")
                if len(pairs):
                    t,left,right=pairs.T
                    vi=model.faces[torch.stack((left,right),1)].long().reshape(len(pairs),6)
                    idx,slot=torch.where(weights[t]>0.)
                    cap[slot[:,None],vi[idx]]*=.30 if frac<.72 else 0.
        reg,flips,b1=barrier(xyz,xyz-base[::samples])
        control,_,b2=targets(v+shape,shape)
        stability=(shape.roll(-1,0)+shape.roll(1,0)-2*shape).square().sum()
        surface=(.027-.021*frac)*control+(b1+b2)*(.14+.8*frac**2) if strict else .075*control
        loss=(1.-.88*frac**2)*(weight*reg+.0005*stability+.0002*shape.square().sum())+surface
        loss=loss+6.*contact_loss(active,field,base,weights,shape)
        if anchors is not None:loss=loss+(.5+.7*frac)*anchors.loss(xyz)
        if it%10==0 or it==steps:
            row=dict(step=it,iou=float(score.mean()),low=float(score.min()),hits=active.total,
                     peak=active.peak,flips=int(flips),side=float(score[:,view].mean()),
                     count=int((score>=.99).sum()),maximum=float((xyz-base[::samples]).norm(dim=2).max()))
            if anchors is not None:
                dist=anchors.distance(key)
                row.update(uncovered=int((dist>=0.).sum()),gap=float(dist.max()))
            if not np.isfinite(float(loss.detach())):raise ValueError("Invalid fit")
            history.append(row)
            merit=row['iou']+(.0007 if strict else .02)*(row['low']-history[0]['low'])-.0000004*active.total-.000002*row['flips']
            if anchors is not None:merit-=.00025*row["uncovered"]+.0002*max(0.,row["gap"])
            if best is None or merit>best[0]:best=merit,shape.detach().clone(),it
            if it%50==0 or it==steps:tick(row)
        if it==steps:break
        opt.zero_grad(set_to_none=True)
        torch.autograd.backward((xyz,loss),(grad,torch.ones_like(loss)))
        opt.step()
        with torch.no_grad():
            shape.mul_((cap[:,:,None]/shape.norm(dim=2,keepdim=True).clamp_min(.001)).clamp_max(1.))
    selected=best[1]
    with torch.no_grad():
        for trial in range(10):
            candidates=poses(field,base,weights,selected)
            pairs=active.refresh(candidates.contiguous())
            if not len(pairs):break
            t,left,right=pairs.T
            protected=torch.unique(model.faces[torch.stack((left,right),1)]).long()
            selected[:,protected]=0.
        else:raise ValueError("Could not restore a clean clip")
        _,scores=model.forces(candidates[::samples].contiguous(),per_view=True)
        tick(("projected",trial,int(best[2]),float(scores.mean()),float(scores.min()),int((scores>=.99).sum()),float(scores[:,view].mean())))
    return selected.cpu().numpy(),history,best[2]