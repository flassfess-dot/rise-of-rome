"""Recover a rigid narrow feature and resolve the remaining contacts on the mounted rig."""
from copy import deepcopy
from dataclasses import replace
import numpy as np
import torch

from night_hull import native
from night_worker import save,sha
from refine_contact import detect
from refine_contours import Kernels,Silhouettes,gpu
from refine_fold import metrics,replay
from refine_hoof_fit import condition,envelope
from refine_islands import subset
from refine_resurface import Anchors,shell_support,signed_distance
from refine_rolling import pieces
from refine_source import ROOT
from refine_subframe import affine
from refine_thin import add_line,calibrate,evaluate
from refine_turn import separate_rest


# The centers and time ranges refer to the 45-phase surface rig in polish_v30.
CURVES=[
    (6.7,10.8,[-2.17,-4.17,-7.68],[(46,.46),(143,.48),(115,.15),(10,-.54),(112,-.47),(177,-.5),(68,-.1)]),
    (9.,7.8,[-.25,.94,-1.75],[(107,1.)]),
    (8.5,6.8,[.48,-3.22,.42],[(160,1.)]),
]


def separate(skin):
    pos=skin.pos.copy()
    for mean,width,vector,coeff in CURVES:
        for j,g in coeff:
            pos[:,j]+=envelope(len(pos),mean,width)[:,None]*g*vector
    return replace(skin,pos=pos)


def measure_line(seq,tick):
    # Median of the span measured by refine_thin.candidate in eleven phases.
    rough=np.array([[-54.6,-31.6,173.4],[-1.8,83.,140.3]])
    path,radius=calibrate(seq,np.tile(rough[None],(seq.period,1,1)),tick)
    return path,radius


def placement(path):
    line=path.mean(0)
    if np.max(np.linalg.norm(path-line,axis=2))>.25:raise ValueError("Not a stationary feature")
    axis=line[1]-line[0]
    length=np.linalg.norm(axis)
    axis/=length
    lateral=np.cross(axis,[0.,0.,1.])
    lateral/=np.linalg.norm(lateral)
    axes=np.stack([axis,lateral,np.cross(axis,lateral)],1)
    return line,axes,length


def support(mesh,skin,line,axes,length):
    def fade(x):
        x=np.clip(x,0,1)
        return x*x*(3.-2*x)
    coords=(mesh.vertices-line[0])@axes
    x,y,z=coords.T
    radial=np.sqrt((y+3.)**2+z**2)
    mix=fade((24.-radial)/21.)*fade((28.-np.abs(x-64))/17.)
    out=mesh.copy()
    out.vertices+=6.1*(mix[:,None]*axes[:,1])
    start=np.linalg.norm(coords,axis=1)
    end=np.linalg.norm(coords-[[length,0,0]],axis=1)
    amount=np.maximum(mix*.96,fade((17.-np.minimum(start,end))/11.))
    modified=deepcopy(skin)
    # Repurpose an unused local control left by the four detached components.
    control=4
    if np.any((skin.ids==control)&(skin.weights>0)) or control in skin.parents:
        raise ValueError("Expected an unused leaf")
    modified.parents[control]=0
    modified.world[:,control]=np.eye(3)
    modified.pos[:,control]=skin.joints[control]
    modified.names[control]="Detail.Support"
    ids=np.column_stack([skin.ids,np.full(len(amount),control)])
    weights=np.column_stack([skin.weights*(1-amount[:,None]),amount])
    take=np.argsort(-weights,axis=1)[:,:4]
    active=amount>0
    modified.ids[active]=np.take_along_axis(ids,take,axis=1)[active]
    selected=np.take_along_axis(weights,take,axis=1)
    modified.weights[active]=(selected/selected.sum(1,keepdims=True))[active]
    return out,modified


def relieve(mesh,skin,n,reference,original,centers,axes,goal,model,tick,steps=300):
    """Refit the surrounding surface with the new detail held fixed."""
    from refine_contact import Contact
    a=gpu(mesh.vertices)
    p=gpu(centers)
    field=affine(skin,16)
    body=(field[...,:3]@a[None,:,:,None])[...,0]+field[...,3]
    coords=(a[:n]-p[0])@gpu(axes)
    around=(coords[:,0]-64.).abs()<44.
    active=around&(coords[:,1:].norm(dim=1)<32.)
    active|=((a[:n]-gpu(original.vertices)).norm(dim=1)>.0005)&around
    ids=torch.where(active)[0]
    tf=model.faces.long()
    ft=tf[torch.isin(tf,ids).any(1)]
    e=gpu(mesh.edges_unique,torch.long)
    e=e[torch.isin(e,ids).any(1)]
    fr=gpu(original.vertices)
    ref=reference[::16]
    base=body[::16]
    L=field[:,ids,:,:3].contiguous()
    del field
    plane=gpu(axes[:,1:])
    contact=Contact(model)
    if goal is not None:
        candidates=[]
        for i,pin in enumerate(goal.t):
            projected=base[pin]@goal.view[i]
            tr=projected[tf]
            dist=signed_distance(tr[None,:,:,:2]-goal.goal[i])[0]
            candidates.append(tf[dist.topk(48,largest=False).indices])
        goal.faces=torch.stack(candidates)
    w=torch.zeros((len(ids),3),device=a.device,requires_grad=True)
    opt=torch.optim.Adam([w],lr=.04)
    best=None
    def normal(x):
        i,j,h=ft.T
        return torch.linalg.cross(x[:,j]-x[:,i],x[:,h]-x[:,i])
    def values(x):
        length=(x[:,e[:,0]]-x[:,e[:,1]]).norm(dim=2)
        return normal(x),length
    orig,length=values(torch.cat([ref,fr[None]]))
    area=orig.norm(dim=2)
    unit=orig/area[:,:,None].clamp_min(.001)
    for it in range(steps+1):
        frac=it/steps
        opt.param_groups[0]['lr']=.048*(1.-.98*frac)
        shift=(L[::16]@w[None,:,:,None])[...,0]
        x=base.index_copy(1,ids,base[:,ids]+shift)
        rest=a.index_copy(0,ids,a[ids]+w)
        trial=torch.cat([x,rest[None]])
        if it%10==0:
            with torch.no_grad():
                frames=body.index_copy(1,ids,body[:,ids]+(L@w[None,:,:,None])[...,0])
                contact.refresh(torch.cat([frames,rest[None]]))
        grad,score=model.forces(x.detach().contiguous(),limit=3.,fine=.45+.94*frac,per_view=True)
        now,l=values(trial)
        signed=(unit*now).sum(2)
        ratio=l/length
        dst=goal.distance(x) if goal is not None else None
        loss=(.012*(x[:,ids]-ref[:,ids]).square().sum()+.07*w.square().sum()
              +.085*(l-length).square().sum()+2.1*((.77-ratio).relu().square()+(ratio-1.28).relu().square()).sum()
              +2.1*(.52*area-signed).relu().square().div(area.clamp_min(.02)).sum())
        legs=(trial[:,ft]-p[0])@plane
        gap0=signed_distance(legs)
        loss+=70.*(.81-gap0).relu().square().sum()
        if contact.entries is not None and len(contact.entries[0]):
            t,u,b,dirs=contact.entries
            def evalset(idx):
                lookup=torch.searchsorted(ids,idx.long()).clamp_max(len(ids)-1)
                time=t.clamp_max(len(L)-1)
                basepos=body[time[:,None],idx]
                motion=(L[time[:,None],lookup]@w[lookup,...,None])[...,0]
                trans=torch.where((t>=len(L))[:,None,None],w[lookup],motion)
                return torch.where((t>=len(L))[:,None,None],a[idx],basepos)+trans*(ids[lookup]==idx)[:,:,None]
            gap=(evalset(u)*dirs[:,None]).sum(2).amin(1)-(evalset(b)*dirs[:,None]).sum(2).amax(1)
            loss+=10.*(.06-gap).relu().square().sum()
        if goal is not None:loss+=105.*(dst+.06).relu().square().sum()
        if it%10==0:
            miss=0. if dst is None else float((dst+.05).relu().sum().detach())
            merit=float(score.mean()+.025*score.min())-.00004*contact.total-.0002*miss
            if best is None or merit>best[0]:best=merit,it,w.detach().clone()
            if it%60==0:tick((it,float(score.mean()),float(score.min()),contact.total,miss,float((signed/area).min()),float(ratio.min()),float(ratio.max())))
        opt.zero_grad(set_to_none=True)
        torch.autograd.backward((x,loss),(grad,torch.ones_like(loss)))
        opt.step()
    out=mesh.copy()
    out.vertices[ids.cpu().numpy()]+=best[2].cpu().numpy()
    tick(("relief",best[1],len(ids)))
    return out


def restore_bind(out,fixed,reference,tick):
    """Treat intersecting adjacent faces together and blend into the earlier clean patch."""
    from scipy.spatial import cKDTree
    k=Kernels()
    tf=gpu(out.faces,torch.int32)
    pairs=detect(k,gpu(out.vertices)[None],tf).cpu().numpy()
    if not len(pairs):return out,dict(pairs=0,maximum_px=0.,radius=0.)
    region=np.unique(out.faces[pairs[:,1:]])
    n=len(reference.vertices)
    if region.max()>=n:raise ValueError("Check the narrow component")
    distances=cKDTree(out.vertices[region]).query(out.vertices[:n])[0]
    for width in [4.,7.,10.,14.,21.,28.,35.]:
        probe=out.copy()
        q=np.clip(1.-distances/width,0.,1.)
        mix=q*q*(3.-2*q)
        probe.vertices[:n]+=(reference.vertices-probe.vertices[:n])*mix[:,None]
        poses=replay(gpu(probe.vertices),fixed)
        if not len(detect(k,torch.cat([poses,gpu(probe.vertices)[None]]),tf)):
            step=float(np.linalg.norm(probe.vertices-out.vertices,axis=-1).max())
            tick(("bind patch",len(region),width,step))
            return probe,dict(pairs=len(pairs),maximum_px=step,radius=width)
    raise ValueError("Could not restore a clean bind")


def refit(seq,angle,mesh,skin,tick,src,bind):
    from scipy.spatial import cKDTree
    if src.name!="horse_archer" or seq.period!=45 or angle!=30 or bind!=32:
        raise ValueError("This solver requires the mounted 45-phase registration")
    parts=pieces(mesh)
    if (list(map(len,parts[1:]))!=[7,4,4,4] or len(mesh.vertices)!=11964 or
            set(skin.ids[np.concatenate(parts[1:]),0])!={1,2,3,4}):
        raise ValueError("Different source topology")
    k=Kernels()
    prior=replay(gpu(mesh.vertices),skin)
    f=gpu(mesh.faces,torch.int32)
    rest=detect(k,gpu(mesh.vertices)[None],f).cpu().numpy()
    initial=detect(k,prior,f)
    adjusted,_,rest_info=separate_rest(mesh,prior,affine(skin,16),f,rest)
    group=np.concatenate(parts[1:])
    crossings=np.isin(mesh.faces[initial[:,1:].cpu().numpy(),0],group).any(1)
    if not (crossings.any() and (~crossings).any()):raise ValueError("Unexpected contact pattern")
    detail=shell_support(k,seq,angle,mesh,prior[::16],group)
    if not 0<len(detail["pins"])<=detail["background"]:raise ValueError("Inspect the detached details")
    detail.update(vertices=group.tolist(),joint=4,samples=len(prior),contacts=int(crossings.sum()),
                  diameter_px=max(float(np.linalg.norm(np.ptp(mesh.vertices[s],axis=0))) for s in parts[1:]))
    m,rig=subset(adjusted,separate(skin),parts[1:])
    n=len(m.vertices)
    posed=replay(gpu(m.vertices),rig)
    body=gpu(m.faces,torch.int32)
    if len(detect(k,posed,body)):raise ValueError("Limb still crossing")
    key=sha(src/"walk.glb")
    cache=ROOT/"rider"/(key+".npz")
    if cache.is_file():
        with np.load(cache,allow_pickle=False) as pack:
            if str(pack["source"])!=key:raise ValueError("Different motion")
            path,radius=pack["path"],float(pack["radius"])
            vertices,weights=pack["vertices"],pack["weights"]
    else:
        path,radius=measure_line(seq,tick)
    line,axes,length=placement(path)
    aim=np.tile((line+np.array([[.87],[-1.16]])*axes[:,0])[None],(seq.period,1,1))
    out,supported=support(m,rig,line,axes,length)
    out,supported=add_line(out,supported,aim,bind,radius*1.024)
    tf=gpu(out.faces,torch.int32)
    # Only pixels not already covered by the new rigid component require a soft target.
    pins=detail["pins"]
    anchors=Anchors(seq,angle,pins)
    anchors.faces=tf[tf[:,0]>=n][None].long().expand(len(pins),-1,-1)
    distances=anchors.distance(gpu(supported.points(out.vertices)))
    other=[p for p,dist in zip(pins,distances.tolist()) if dist>=0]
    if not 0<len(other)<len(pins):raise ValueError("Expected complementary contour samples")
    if cache.is_file():
        if (vertices.shape!=out.vertices.shape or weights.shape!=supported.weights.shape or
                np.min(weights)<0 or not np.allclose(weights.sum(1),1.,rtol=0.,atol=.00001)
                or not np.array_equal(vertices[n:],out.vertices[n:])):
            raise ValueError("Invalid cached geometry")
        out.vertices=vertices
        fixed=replace(supported,weights=weights)
    else:
        fixed=condition(out,supported,tick)
        model=Silhouettes(seq,angle,out)
        out=relieve(out,fixed,n,posed,m,line,axes,Anchors(seq,angle,other),model,tick)
        del model
    out,cleanup=restore_bind(out,fixed,m,tick)
    new=replay(gpu(out.vertices),fixed)
    if len(detect(k,new,tf)):raise ValueError("Motion still intersects")
    active=torch.where((new[:,:n]-posed).norm(dim=2).amax(0)>.0005)[0]
    if not len(active):raise ValueError("Missing clearance adjustment")
    stats=metrics(m,posed,new[:,:n],active)
    locked=np.r_[np.arange(n,len(out.vertices)),np.where(cKDTree(aim[0]).query(out.vertices[:n])[0]<3.2)[0]]
    stats.update(before_contacts=len(initial),components=len(parts)-1,retained=len(pins)-len(other),
                 remainder=len(other),rest=rest_info,cleanup=cleanup,affected=len(active),body_vertices=n,
                 guide_count=len(locked)-len(out.vertices)+n,detail_count=len(out.vertices)-n,
                 target_length=float(length),length=float(np.linalg.norm(aim[0,1]-aim[0,0])),
                 radius=radius*1.024,phases=len(aim),views=32)
    if not cache.is_file():
        cache.parent.mkdir(parents=True,exist_ok=True)
        with cache.open("xb") as stream:
            np.savez_compressed(stream,source=key,path=path,radius=radius,vertices=out.vertices,weights=fixed.weights)
    tick(("surface and contour",stats))
    detail.update(locked=locked,fit_pins=other,rider=stats,aim=aim)
    return out,fixed,detail


def bake_rig(seq,angle,bind,folder,unit,mesh,skin,detail):
    from texture import bake,verify_glb
    refs=folder/"views"
    refs.mkdir(parents=True)
    for d in range(32):seq.frame(d,bind).save(refs/f"{d:02}.png")
    bake(seq.orbit,angle,refs,mesh.vertices,mesh.faces,1024,folder)
    verify_glb((folder/"model.glb").read_bytes(),len(mesh.faces),1024)
    skin.export(mesh.vertices,folder,unit,seq.orbit.meters_per_pixel)
    save(folder.parent/"feature.json",dict(joint="Detail.01",vertices=detail["rider"]["detail_count"],
        meters_per_pixel=seq.orbit.meters_per_pixel,length=detail["rider"]["length"]))
    np.save(folder.parent/"line-fit.npy",detail["aim"])


def verify_rider(seq,src,dest,detail):
    stats=detail["rider"]
    old,new=evaluate(native(ROOT),seq,detail["aim"],src,dest)
    region=dict(radius=stats["radius"],before=old,after=new)
    stats["narrow"]=region
    save(dest/"detail.json",region)
    return stats