"""Separate a folded elbow and repair a discontinuous knee with the foot locked."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
import torch

from refine_contact import Contact,detect
from refine_contours import Kernels,gpu
from refine_fold import metrics,replay
from refine_guard_correct import triangle_ratios
from refine_islands import subset
from refine_rebind import displacement,isolated_leaf
from refine_resurface import shell_support
from refine_rolling import pieces
from refine_subframe import repair,subposes
from rig_gltf import TO_GLTF,accessor,read_glb,save_glb


def leg_axes(segment):
    norm=np.linalg.norm(segment,axis=-1,keepdims=True)
    if np.any(norm<1.e-6):raise ValueError("Degenerate leg segment")
    z=segment/norm
    y=np.cross(z,[1.,0.,0.])
    length=np.linalg.norm(y,axis=-1,keepdims=True)
    if np.any(length<1.e-6):raise ValueError("Indeterminate leg orientation")
    y/=length
    return np.stack((np.cross(y,z),y,z),axis=-1)


def leg_speed(world,upper,lower):
    local=world[:,upper].transpose(0,2,1)@world[:,lower]
    change=local.transpose(0,2,1)@np.roll(local,-1,axis=0)
    return float(np.rad2deg(Rotation.from_matrix(change).magnitude()).max())


def smooth_leg(skin,side,sigma):
    """Filter the bone directions around the loop, working back from the ankle."""
    if side not in ("L","R") or not .4<=sigma<=2.:raise ValueError("Invalid leg settings")
    idx=[skin.names.index(label+"."+side) for label in ("Thigh","Shin","Foot")]
    hip,knee,ankle=idx
    if (skin.parents[knee]!=hip or skin.parents[ankle]!=knee or
            any(p in idx and j not in idx for j,p in enumerate(skin.parents))):
        raise ValueError("Unexpected leg hierarchy")
    p=skin.pos.copy()
    r=skin.world.copy()
    drift=0.
    for j,k in ((knee,ankle),(hip,knee)):
        ref=skin.joints[k]-skin.joints[j]
        orig=skin.pos[:,k]-skin.pos[:,j]
        av=gaussian_filter1d(orig,sigma,axis=0,mode="wrap")
        r[:,j]=leg_axes(av)@leg_axes(ref).T
        p[:,j]=p[:,k]-r[:,j]@ref
        drift=max(drift,float(np.abs(np.linalg.norm(p[:,k]-p[:,j],axis=1)-np.linalg.norm(ref)).max()))
    return replace(skin,world=r,pos=p),dict(leg=idx,side=side,sigma=sigma,length_error=drift,
                foot_error=float(np.linalg.norm(p[:,ankle]-skin.pos[:,ankle],axis=1).max()),
                before_deg=leg_speed(skin.world,hip,knee),after_deg=leg_speed(r,hip,knee))


def save_pose(source,target,scale,skin,track):
    """Update the local curves in the orientation of the source inverse bind matrices."""
    tree,raw=read_glb(source)
    raw=bytearray(raw)
    rig,=tree["skins"]
    clip,=tree["animations"]
    inv=accessor(tree,raw,rig["inverseBindMatrices"]).reshape(-1,4,4).transpose(0,2,1)
    orient=TO_GLTF.T@inv[:,:3,:3].transpose(0,2,1)
    def write(j,kind,value):
        target=dict(node=rig["joints"][j],path=kind)
        matches=[c for c in clip["channels"] if c["target"]==target]
        if not matches and kind=="translation" and np.allclose(
                value,tree["nodes"][target["node"]][kind],rtol=0.,atol=.000001):
            return
        entry,=matches
        sampler=clip["samplers"][entry["sampler"]]
        slot=sampler["output"]
        if (sampler.get("interpolation","LINEAR")!="LINEAR" or
                sum(clip["samplers"][c["sampler"]]["output"]==slot for c in clip["channels"])!=1):
            raise ValueError("Expected distinct linear curves")
        buffer=accessor(tree,raw,slot)
        if value.shape!=buffer[:-1].shape:raise ValueError("Mismatched schedule")
        buffer[:-1]=value
        buffer[-1]=value[0]
        if kind=="rotation":
            for t in range(1,len(buffer)):
                if np.dot(buffer[t],buffer[t-1])<0:buffer[t]*=-1
    if "controls" in track:
        from refine_articulation import branch
        rotations=channels=track["controls"]
        branch(skin,channels)
    else:
        rotations=track["leg"]
        channels=[track["joint"],*rotations]
    for j in channels:
        parent=skin.parents[j]
        if parent<0:raise ValueError("Cannot change root")
        basis=orient[parent].T@skin.world[:,parent].transpose(0,2,1)
        rel=(basis@(skin.pos[:,j]-skin.pos[:,parent])[...,None])[...,0]
        write(j,"translation",rel*scale)
        if j in rotations:
            rot=basis@skin.world[:,j]@orient[j]
            write(j,"rotation",Rotation.from_matrix(rot).as_quat())
    save_glb(tree,raw,target)


def release(k,mesh,skin,prior,joint,vector,tick):
    """Relieve a persistent overlap with a local translation and small changes in skin weights."""
    if (not 0<joint<len(skin.names) or not skin.names[joint].startswith("Surface.")
            or joint in skin.parents or not 0<np.linalg.norm(vector)<=5.):
        raise ValueError("Requires a leaf surface control")
    w=gpu((skin.weights*(skin.ids==joint)).sum(1))
    moving=w>.0005
    if not 0<int(moving.sum())<.05*len(w):raise ValueError("Not a local patch")
    lower=prior[:,moving].amin((0,1))-9.
    upper=prior[:,moving].amax((0,1))+9.
    near=((prior>=lower)&(prior<=upper)).all(2).any(0)
    faces=gpu(mesh.faces,torch.int32)
    region=faces[near[faces.long()].any(1)]
    idx,raw=torch.unique(region.long(),return_inverse=True)
    contact=Contact(SimpleNamespace(k=k,faces=raw.int().contiguous()))
    affected=moving[idx]
    tf=raw[affected[raw].any(1)]
    edges=torch.unique(torch.sort(torch.cat((tf[:,:2],tf[:,1:],tf[:,[2,0]])),1).values,dim=0)
    edges=edges[affected[edges].any(1)]
    a,b=edges.T
    rest=gpu(mesh.vertices)[idx]
    local=prior[:,idx]
    base=torch.cat([local,rest[None]])
    ids=idx.cpu().numpy()
    ji=skin.ids[ids]
    initial=gpu(skin.weights[ids])
    r,p=subposes(skin,16)
    rotation=gpu(r[:,ji])
    bias=gpu(p[:,ji])-(rotation@gpu(skin.joints[ji])[None,...,None])[...,0]
    span=(rotation*initial[None,:,:,None,None]).sum(2)
    span=torch.cat([span,torch.eye(3,device='cuda').expand(1,len(idx),3,3)])
    length=(rest[a]-rest[b]).norm(dim=1)
    ratio=(base[:,a]-base[:,b]).norm(dim=2)/length
    floor,ceiling=ratio.min(),ratio.max()
    move=displacement(gpu([vector]*len(skin.pos)),gpu(r[:,skin.parents[joint]]))
    movement=torch.cat([move[:,None]*w[idx][None,:,None],torch.zeros_like(base[:1])])
    impact=(rotation@rest[None,:,None,:,None])[...,0]+bias-local[:,:,None]
    impact+=move[:,None,None]*gpu(ji==joint)[None,:,:,None]
    changes=torch.zeros_like(initial,requires_grad=True)
    offsets=torch.zeros_like(rest,requires_grad=True)
    adam=torch.optim.Adam([dict(params=[changes],lr=.002),dict(params=[offsets],lr=.009)])
    for it in range(161):
        shifts=(initial+changes*affected[:,None]).clamp_min(.00002)
        delta=(shifts/shifts.sum(1,keepdim=True)-initial)*affected[:,None]
        diff=offsets*affected[:,None]
        trial=base+movement+(span@diff[None,:,:,None])[...,0]
        correction=impact+(rotation@diff[None,:,None,:,None])[...,0]
        trial=torch.cat([trial[:-1]+(correction*delta[None,:,:,None]).sum(2),trial[-1:]])
        if it%10==0:
            with torch.no_grad():
                pairs=contact.refresh(trial.contiguous())
                hits=int(affected[raw[pairs[:,1:]]].any((1,2)).sum())
                if it%50==0 or hits==0:tick(("elbow",it,hits))
                if not hits and float(delta.abs().max())<=.16:
                    fixed=mesh.copy()
                    fixed.vertices[ids]+=diff.cpu().numpy()
                    rig=replace(skin,weights=skin.weights.copy(),pos=skin.pos.copy())
                    rig.weights[ids]+=delta.cpu().numpy()
                    rig.pos[:,joint]+=rig.world[:,rig.parents[joint]]@np.asarray(vector)
                    moved=replay(gpu(fixed.vertices),rig)
                    clashes=detect(k,moved,faces)
                    if moving[faces[clashes[:,1:]].long()].any():continue
                    active=torch.where((prior-moved).norm(dim=2).amax(0)>.0005)[0]
                    check=metrics(fixed,prior,moved,active)
                    before,after=check["before"],check["after"]
                    if (not after["reversals"] and after["compression"]>=before["compression"] and
                            after["stretch"]<=before["stretch"] and after["strain"]<=before["strain"] and
                            check["area_min"]>=.43):
                        check.update(iteration=it,affected=len(active),max_weight_change=float(delta.abs().max()),
                                     rest_px=float(diff.norm(dim=1).max()),offset=vector)
                        return fixed,rig,check
        area,lr=triangle_ratios(base,trial,tf,edges)
        length_ratio=(trial[:,a]-trial[:,b]).norm(dim=2)/length
        loss=(.002*offsets.square().sum()+.07*delta.square().sum()+contact.loss(trial)
              +2.*(.49-area).relu().square().sum()+.09*((.675-lr).relu().square()+(lr-1.6).relu().square()).sum()
              +((floor-length_ratio).relu().square()+(length_ratio-ceiling).relu().square()).sum())
        adam.zero_grad(set_to_none=True)
        loss.backward()
        for i,rate in enumerate((.002,.009)):adam.param_groups[i]['lr']=rate*(1.-.88*it/160)
        adam.step()
        with torch.no_grad():
            offsets.mul_((.22/offsets.norm(dim=1,keepdim=True).clamp_min(.001)).clamp_max(1.))
    raise ValueError("Cannot separate this joint safely")


def refit(seq,angle,mesh,skin,tick,settings):
    side,control,*args=settings
    joint=int(control)
    *vector,sigma=map(float,args)
    k=Kernels()
    parts=pieces(mesh)
    if len(parts)!=2 or len(parts[1])!=4:raise ValueError("Requires a hidden tetrahedron")
    s=parts[1]
    isolated_leaf(skin,s)
    diameter=float(np.linalg.norm(np.ptp(mesh.vertices[s],axis=0)))
    if diameter>2.:raise ValueError("Detached geometry too large")
    v=gpu(mesh.vertices)
    prior=replay(v,skin)
    hidden=shell_support(k,seq,angle,mesh,prior[::16],s)
    if hidden["visible"] or hidden["pins"] or hidden["background"]:
        raise ValueError("Fragment has visible support")
    pairs=detect(k,prior,gpu(mesh.faces,torch.int32))
    contacts=int(np.isin(mesh.faces[pairs[:,1:].cpu().numpy(),0],s).any(1).sum())
    if not contacts:raise ValueError("Detached shell is clean")
    base,rig=subset(mesh,skin,[s])
    old=prior[:,~np.isin(np.arange(len(v)),s)].contiguous()
    del prior
    m,rig,arm=release(k,base,rig,old,joint,vector,tick)
    smooth,track=smooth_leg(rig,side,sigma)
    track.update(joint=joint,arm=arm)
    if not (track["before_deg"]>150. and track["after_deg"]<90. and
            track["foot_error"]==0 and track["length_error"]<.0001):
        raise ValueError("Invalid motion refit")
    fixed,history=repair(m,smooth,tick,iterations=60,include_rest=True,substeps=16)
    new=replay(gpu(fixed.vertices),smooth)
    whole=torch.cat([new,gpu(fixed.vertices)[None]])
    if len(detect(k,whole,gpu(fixed.faces,torch.int32))):raise ValueError("Still crossing")
    active=torch.where((old-new).norm(dim=2).amax(0)>.0005)[0]
    stats=metrics(fixed,old,new,active)
    a,b=stats["before"],stats["after"]
    # A crossed, reversing face at an intermediate pose is an invalid orientation reference.
    # Check normals throughout the repaired cycle, and compare strain against the original.
    if (not a["reversals"] or b["reversals"] or b["stretch"]>=a["stretch"] or
            b["compression"]<=a["compression"] or b["strain"]>=a["strain"]):
        raise ValueError("Residual instability")
    stats.update(diameter_px=diameter,hidden=len(s),hidden_contacts=contacts,
                 visible=len(hidden["visible"]),background=hidden["background"],
                 views=seq.period*32,samples=len(old),affected=len(active),body_vertices=len(base.vertices),
                 adjustment=float(np.linalg.norm(fixed.vertices-base.vertices,axis=1).max()),
                 iterations=len(history),contacts=len(pairs),**track)
    if stats["adjustment"]>.22 or len(active)>.2*len(base.vertices):raise ValueError("Nonlocal edit")
    tick(("stride",stats))
    return base,fixed,smooth,stats