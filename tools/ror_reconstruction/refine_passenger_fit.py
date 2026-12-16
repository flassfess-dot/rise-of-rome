"""Fit shared pre-skin trajectories of passengers and horses in all obstructed views."""
import argparse
from shutil import copyfile

import numpy as np
import torch
import trimesh

from night_worker import save,sha
from refine_action_bundle import checked
from refine_cart_views import Kernels,light,gpu
from refine_correct import corrections,schedule
from refine_guard_correct import triangle_ratios,soften
from refine_impact import sweep
from refine_rim_contact import gaps
from refine_rim_fit import read,smooth
from refine_silhouette_fit import metric,bound
from refine_source import output_folder,discover,ASSETS,PixelCentre
from refine_wood_fit import Wood,MODELS


class Passenger(Wood):
    def __init__(self,k,src,seq,pack,f,tag,sk,horse=False):
        super().__init__(k,src,seq,pack,f,tag,sk,driver=not horse,horse=horse)
        self.w=gpu(pack["weights"])
        self.proj=(self.w.T@self.w+.08*torch.eye(self.w.shape[1],device="cuda")).inverse()@self.w.T

    def pose(self,delta):
        return (self.orig+(self.rot@corrections(self.w,delta)[...,None])[...,0]).contiguous()

    def target(self,points,fine,limit,strength):
        return super().target(points,fine,limit,strength,12.,17.)


def diffuse(a):
    s=smooth(a)
    def run(d):
        x=d.transpose(0,1)
        return s(x.flatten(1)).reshape_as(x).transpose(0,1)
    return run


def repair(a,d,live,budget,steps):
    for _ in range(steps):
        shift=metric(a,a.prev,a.prev,(a.prev+d).contiguous(),live,False)
        d=bound(d+.9*shift,budget)
        p=a.pose(d)
        alt=metric(a,a.orig,a.orig,p,live,False)
        other=corrections(a.proj,(a.rot.transpose(-1,-2)@alt[...,None])[...,0])
        d=bound(d+.91*other,budget)
    return d


def check(a,d):
    p=a.pose(d)
    f=a.faces.long()
    e=a.edges[:,:2].long()
    r,l=triangle_ratios(torch.cat([a.prev,a.orig]),torch.cat([a.prev+d,p]),f,e)
    x,y,_,ex=a.counts(p)
    change=(a.union-a.ref)-(y-x)
    h=p-a.orig
    acc=(h.roll(-1,0)+h.roll(1,0)-2*h).norm(dim=2)
    return dict(gain=change.mean().item(),won=(change>0).sum().item(),lost=(change<0).sum().item(),
                extra=ex.mean().item(),worst=change.min().item(),acc=acc.max().item(),mean_acc=acc.mean().item(),
                size=d.norm(dim=2).max().item(),area=r.min().item(),short=l.min().item(),long=l.max().item())


@torch.no_grad()
def optimize(a,steps,cap,strength):
    blur=diffuse(a)
    budget=cap*strength[None,:,None]
    live=(strength>0).int()
    d=torch.zeros_like(a.prev)
    velocity=d.clone()
    best=d.clone()
    best_loss=float('inf')
    for it in range(steps+1):
        frac=it/steps
        if it%6==0 or it==steps:
            bad=a.contacts(d)
            if bad is not None:
                budget[:,bad]=torch.minimum(budget[:,bad],.38*d[:,bad].norm(dim=2,keepdim=True).amax(0,keepdim=True))
                d=repair(a,bound(d,budget),live,budget,3)
        g,diff=a.target(a.pose(d),.15+3.46*frac,5.3-3.8*frac,1.+frac*4.)
        cost=diff-(a.union-a.ref)
        loss=cost.mean().item()+6.*(cost+8.).clamp_min(0.).mean().item()
        if it%18==0 or it==steps:
            print(it,"gain",round(-cost.mean().item(),2),"retreat",int(cost.max().item()),"losses",int((cost>0).sum().item()),
                  "bad",0 if bad is None else len(bad),flush=True)
        if loss<best_loss and (it%6==0 or it==steps):
            best=d.clone()
            best_loss=loss
        if it==steps:break
        g=(a.rot.transpose(-1,-2)@g[...,None])[...,0]
        g=corrections(a.w.T if it%3 else a.proj,g)
        for _ in range(3 if frac<.3 else 1):g=blur(g)
        velocity=velocity*.64+.36*g
        step=.203*(1-frac)**1.15+.001
        update=blur(velocity/(.003+velocity.norm(dim=2,keepdim=True)))
        d=bound(d-step*update,budget)
        d+=((.15*(1-frac)+.004)*(blur(d)-d)+(.15*(1-frac)+.023)*(d.roll(-1,0)+d.roll(1,0)-2*d))
        d=repair(a,d,live,budget,3)
    raw=refine(a,bound(best,budget),live,budget,82)
    return focus(a,raw,live,cap*strength[None,:,None])


def secure(a,d,live,budget,rounds=10,initial=120):
    f=a.faces.long()
    e=a.edges[:,:2].long()
    before=torch.cat([a.prev,a.orig])
    for turn in range(rounds):
        d=repair(a,d,live,budget,initial if turn==0 else 76)
        p=a.pose(d)
        r,l=triangle_ratios(before,torch.cat([a.prev+d,p]),f,e)
        bad=torch.zeros(a.n,dtype=torch.bool,device=d.device)
        bad[f[(r<.496).any(0)]]=True
        bad[e[((l<.74)|(l>1.26)).any(0)]]=True
        hit=a.contacts(d)
        if hit is not None:bad[hit]=True
        if not bad.any():return d,budget
        falloff=.32+.68*soften(f,bad,4)
        norm=d.norm(dim=2).amax(0)
        reduced=norm*falloff
        budget=torch.minimum(budget,torch.where((falloff<1.)[None,:,None],reduced[None,:,None],budget))
        d=bound(d,budget)
    raise ValueError("Check collisions and shape")


def refine(a,d,live,budget,steps):
    d,budget=secure(a,d,live,budget)
    print("first",check(a,d),flush=True)
    best=d.clone()
    best_loss=float("inf")
    blur=diffuse(a)
    for it in range(steps+1):
        frac=it/steps
        g,diff=a.target(a.pose(d),3.7+.3*frac,1.35-.45*frac,9.+22.*frac)
        cost=diff-(a.union-a.ref)
        loss=cost.mean().item()+28.*(cost+5.).clamp_min(0.).mean().item()+.8*max(0.,cost.max().item()+3.)
        if it%20==0 or it==steps:
            print("fine",it,round(-cost.mean().item(),2),"retreat",int(cost.max().item()),"losses",int((cost>0).sum().item()),flush=True)
        if loss<best_loss and (it%4==0 or it==steps):
            best=d.clone()
            best_loss=loss
        if it==steps:break
        g=(a.rot.transpose(-1,-2)@g[...,None])[...,0]
        g=corrections(a.w.T if it%3 else a.proj,g)
        step=.027*(1-frac)**1.17+.0009
        update=g/(.009+g.norm(dim=2,keepdim=True))
        d=bound(d-step*(.24*blur(update)+.76*update),budget)
        d+=.15*step*(d.roll(-1,0)+d.roll(1,0)-2*d)
        d=repair(a,d,live,budget,2)
    return secure(a,bound(best,budget),live,budget)[0]


def acceleration(h):
    return h.roll(-1,0)+h.roll(1,0)-2*h


def smooth_time(a,d,budget,turns):
    for _ in range(turns):
        v=acceleration(a.pose(d)-a.orig)
        fix=.30*(v-bound(v,.405))
        d=bound(d+corrections(a.proj,(a.rot.transpose(-1,-2)@fix[...,None])[...,0]),budget)
    return d


def focus(a,d,live,budget,steps=78):
    # Work in model space. Weight the weak views near the current contour
    # more heavily without allowing a correction that depends on the camera.
    best=d.clone()
    best_loss=float("inf")
    d=smooth_time(a,d,budget,24)
    blur=diffuse(a)
    for it in range(steps+1):
        frac=it/steps
        if it%10==0 or it==steps:
            d,budget=secure(a,d,live,budget,initial=44)
        p=a.pose(d)
        pixels,z=a.raster(p)
        diff=((z!=0)^a.truth).sum((2,3),dtype=torch.float32)
        cost=diff-(a.union-a.ref)
        weight=((cost+6.)/7.).clamp(0,3).square()
        if it%10==0 or it==steps:
            loss=cost.mean().item()+1.5*(cost+2.).clamp_min(0.).sum().item()+4.*max(cost.max().item()+3.,0)
            print("focus",it,round(-cost.mean().item(),2),"retreat",int(cost.max().item()),"losses",int((cost>0).sum().item()),flush=True)
            if loss<best_loss:
                best=d.clone()
                best_loss=loss
            if cost.max()<-3:break
        if it==steps:break
        g=torch.zeros_like(p)
        a.k.call("contour_priority",len(a.edges),32,len(g),pixels,a.edges,a.cams,z,a.sdf,g,
                      a.n,len(a.edges),a.s,1.35 if it%4==0 else .93,3.98,weight.contiguous())
        g=(a.rot.transpose(-1,-2)@g[...,None])[...,0]
        g=corrections(a.w.T if it%3 else a.proj,g)
        step=.024*(1-frac)**1.17+.002
        update=g/(.018+g.norm(dim=2,keepdim=True))
        d=bound(d-step*(.22*blur(update)+.78*update),budget)
        d=repair(a,smooth_time(a,d,budget,2),live,budget,2)
    return best


def missing(a,d,threshold):
    # Only pixels that the updated trajectory got wrong and its source got right.
    old,previous=a.raster(a.orig)
    new,current=a.raster(a.pose(d))
    cost=((current!=0)^a.truth).sum((2,3),dtype=torch.float32)-(a.union-a.ref)
    weak=(cost>=threshold)[:,:,None,None]
    tags=torch.zeros((len(a.orig),a.n),dtype=torch.int32,device=d.device)
    for i,(uv,src,dst) in enumerate(((old,previous,current),(new,current,previous))):
        cover=src*weak
        a.k.call("coverage_changes",len(a.faces),32,len(a.orig),uv,a.faces,cover,dst,
                   a.sdf,tags,a.n,len(a.faces),a.s,i)
    return cost,(tags>=2)


def resolve(a,d,live,budget):
    def risk(cost):
        return ((cost+3.).clamp_min(0.)**2).sum().item()+.02*cost.mean().item()
    best=d.clone()
    best_score=float("inf")
    for it in range(12):
        cost,bad=missing(a,best,-2.)
        best_score=risk(cost)
        if it==0:print("weak",torch.nonzero(cost>=0).cpu().numpy()[:24].tolist(),flush=True)
        if not bad.any() or cost.max()<-2.:break
        affected=corrections(a.w.T,bad.float()[:,:,None].expand(-1,-1,3))
        strength=(affected*1.6).clamp(0,1)
        if it%3==2:
            strength=strength.amax(0,keepdim=True).expand_as(strength)
        orig=best.clone()
        print("repair",it,int(bad.sum()),int(cost.max().item()),round(best_score,2),flush=True)
        for frac in (.045,.15,.4,.85):
            trial=orig*(1.-frac*strength)
            trial,_=secure(a,smooth_time(a,trial,budget,10),live,budget,initial=52)
            x,y,_,_=a.counts(a.pose(trial))
            score=risk((y-x)-(a.union-a.ref))
            if score<best_score:best_score=score;best=trial
        if best_score>=risk(cost) and it%3==2:break
    return best


def rear_coverage(a,seq):
    from refine_cart_views import project
    from refine_waist_sources import cameras
    camera,offset=cameras(seq)
    cam=gpu(camera[24:25])
    q=a.input[1:].contiguous()
    fixed=a.mesh[~a.whole[a.mesh[:,0].long()]].contiguous()
    _,z=project(a.k,q,fixed,cam,160)
    x,y=offset[24]+np.rint(np.array(seq.orbit.anchor)+.5).astype(int)
    truth=gpu(np.stack([np.asarray(seq.frame(24,i).getchannel("A").crop((x,y,x+160,y+160)))>127
                        for i in range(len(q))]),torch.bool)
    roi=torch.zeros_like(truth)
    roi[:,54:78,39:113]=True
    def render(d):
        pts=a.pose(d)
        pixels=torch.empty((45,1,a.n,3),device=d.device)
        cover=z.clone()
        a.k.call("project",a.n,1,45,pts,cam,pixels,a.n)
        a.k.call("depth",len(a.faces),1,45,pixels,a.faces,cover,a.n,len(a.faces),160)
        mask=cover[:,0]!=0
        diff=((mask^truth)&roi).sum((1,2))
        left=(~mask[:,54:78,39:64]).sum((1,2))
        right=(~mask[:,54:78,92:113]).sum((1,2))
        return diff,mask,left-right,pixels
    return render,truth,roi


@torch.no_grad()
def opening(a,d,live,budget,seq):
    render,truth,roi=rear_coverage(a,seq)
    before,old,order,v=render(torch.zeros_like(d))
    now,cur,side,_=render(d)
    print("rear",float(before.sum()),float(now.sum()),(side*order>0).sum().item(),flush=True)
    if (side*order>0).all() and now.sum()<=before.sum():return d
    # One spatial mask for the whole cycle to avoid making the opening flicker.
    locations=torch.nonzero((old!=cur)&roi&(truth==old))[:,[2,1]].unique(dim=0).float()
    if not len(locations):raise ValueError('Check aperture ordering')
    dist=torch.cdist(v[:,0,:,:2],locations).amin((0,2))
    best=d.clone()
    score=(int(before.sum()),float('inf'))
    for pad in (0.,3.,6.,10.):
        protect=((dist-pad)/9.).clamp(0,1)
        protect=protect.square()*(3.-2.*protect)
        for frac in (.6,.9,1.):
            trial=d*(1.-frac*(1.-protect[None,:,None]))
            trial,_=secure(a,smooth_time(a,trial,budget,10),live,budget,initial=44)
            subset,_,sign,_=render(trial)
            summary=check(a,trial)
            print(pad,frac,int(subset.sum()),summary["worst"],summary["gain"],summary["acc"],flush=True)
            if (sign*order<=0).any() or summary["worst"]<1 or summary["acc"]>.6:continue
            val=(int(subset.sum()),-summary["gain"])
            if val<score:
                score=val
                best=trial
    if score[1]==float('inf'):raise ValueError('Check rear opening')
    return best



def prove(k,pack,f,sk,tolerance=0.):
    v=pack["base"]
    mesh=trimesh.Trimesh(v,f,process=False)
    if not mesh.is_volume:raise ValueError("Check geometry")
    shape=pack["shape"]
    hits=sweep(k,mesh,sk,shape,128)
    near=None
    bad=None
    if len(hits):
        margin=np.vstack(list(gaps(v,f,sk,shape,hits)))
        near=float(margin.min())
        bad=hits[margin.min(1)<=tolerance]
        print("sweep",len(hits),near,len(bad),flush=True)
        if len(bad):return None,np.unique(f[bad[:,1:]])
    return dict(sampled=5760,signals=len(hits),narrow=len(hits)*17,minimum=near),None


def reach(a,seq):
    def ramp(x):
        x=x.clamp(0,1)
        return x*x*(3.-2.*x)
    z=a.orig[:,:,2].amin(0)
    # Lock the support vertices in all poses. Modest freedom at the fetlock.
    strength=ramp((z-4.)/13.)*(.29+.33*ramp((z-20.)/32.)+.38*ramp((z-60.)/38.))
    if seq.unit.name=="chariot_archer":
        from refine_waist_sources import cameras
        cam=gpu(cameras(seq)[0][24])
        pix=a.orig@cam[:,:3].T+cam[:,3]
        x,y=pix[:,:,:2].unbind(-1)
        dist=torch.maximum(torch.maximum(39.-x,x-112.),torch.maximum(54.-y,y-77.))
        strength*=ramp((dist.amin(0)-4.)/11.)
    return strength


def fit(k,src,dest,steps,cap,candidate=None,horse=False,proposal=False):
    checked(src,"result.json")
    pack,f,tag,sk=read(src)
    if not np.allclose(schedule(45,len(pack["shape"])),pack["weights"],atol=1.e-7):
        raise ValueError("Check timing")
    seq=PixelCentre(discover(ASSETS)[src.name])
    a=Passenger(k,src,seq,pack,f,tag,sk,horse)
    if steps<1 or cap<=0:raise ValueError("Check solver parameters")
    if horse:
        strength=reach(a,seq)
    else:
        strength=((a.v[:,2]-104.)/32.).clamp(0,1)
        strength=strength.square()*(3.-2.*strength)
    budget=cap*strength[None,:,None]
    live=(strength>0).int()
    if candidate is None:
        d=optimize(a,steps,cap,strength)
        if not horse or check(a,d)["worst"]<1:d=resolve(a,d,live,budget)
    else:
        d=gpu(np.load(candidate))
        if (d.shape!=a.prev.shape or not torch.isfinite(d).all() or
                (d.norm(dim=2,keepdim=True)>budget+.00001).any() or a.contacts(d) is not None):
            raise ValueError("Invalid candidate")
    if proposal:
        if candidate or not horse:raise ValueError("Proposals require a new horse solve")
        # Save an intermediate control array for donor matching, never an approved model.
        dest.mkdir(exist_ok=False,parents=True)
        np.save(dest/"delta.npy",d.cpu().numpy())
        save(dest/"proposal.json",dict(source=sha(src/"result.json"),steps=steps,cap=cap,
             files={"delta.npy":sha(dest/"delta.npy")}))
        return
    for attempt in range(6):
        if src.name=="chariot_archer":d=opening(a,d,live,budget,seq)
        result=check(a,d)
        print(src.name,result,flush=True)
        mask=a.mask
        updates=d.cpu().numpy()
        p=pack["points"].copy()
        p[:,mask]=a.pose(d).cpu().numpy()
        q=pack["shape"].copy()
        q[:,mask]+=updates
        fixed=~mask
        fixed[mask]=(live==0).cpu().numpy()
        if horse:
            low=pack["points"][:,mask,2].min(1)
            if np.abs(low-p[:,mask,2].min(1)).max()>.0001:raise ValueError("Ground contact changed")
        if (not np.isfinite(p).all() or not np.array_equal(q[:,fixed],pack["shape"][:,fixed])
                or np.abs(p[:,fixed]-pack["points"][:,fixed]).max()>.0001):
            raise ValueError("Changed protected parts")
        p[:,fixed]=pack["points"][:,fixed]
        changed=dict(pack,shape=q,points=p)
        proof,bad=prove(k,changed,f,sk,.015 if horse else 0.)
        if bad is None:break
        affected=bad[mask[bad]]
        if not len(affected):raise ValueError("Collision outside the selected actor")
        hold=torch.zeros(a.n,dtype=torch.bool,device=d.device)
        hold[a.invert[gpu(affected,torch.long)]]=True
        budget*=soften(a.faces.long(),hold,5)[None,:,None]
        d=focus(a,bound(d,budget),live,budget)
        if not horse or check(a,d)["worst"]<1:d=resolve(a,d,live,budget)
    else:raise ValueError("Persistent contact")
    if (result["gain"]<=0 or result["lost"] or result["acc"]>.65 or result["area"]<.495
            or result["short"]<.74 or result["long"]>1.26):
        raise ValueError("Check silhouette and smoothness")
    dest.mkdir(exist_ok=False,parents=True)
    for file in ("skin.npz","standing.npz","surface.npz"):copyfile(src/file,dest/file)
    np.savez(dest/"correction.npz",**changed)
    save(dest/"result.json",dict(parent=src.parent.name,source=sha(src/"result.json"),after=result,
         proof=proof,horse=horse,candidate=sha(candidate) if candidate else None,steps=steps,cap=cap,files={p.name:sha(p) for p in dest.iterdir()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("dest")
    parser.add_argument("names",nargs="+",choices=list(MODELS))
    parser.add_argument("--steps",type=int,default=96)
    parser.add_argument("--cap",type=float,default=4.35)
    parser.add_argument("--candidate")
    parser.add_argument("--horse",action="store_true")
    parser.add_argument("--proposal-only",action="store_true")
    args=parser.parse_args()
    light()
    k=Kernels()
    for name in args.names:
        candidate=output_folder(args.candidate,name)/"delta.npy" if args.candidate else None
        fit(k,output_folder(args.source,name),output_folder(args.dest,name),args.steps,args.cap,candidate,args.horse,args.proposal_only)