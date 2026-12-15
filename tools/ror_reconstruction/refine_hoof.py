"""Reconstruct the folded foreleg from all original camera directions and audit the exported hoof."""
from dataclasses import replace
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch

from night_hull import native,carve
from night_worker import sha
from refine_articulation import Articulation
from refine_contact import detect
from refine_contours import Kernels,gpu
from refine_fold import metrics,replay
from refine_islands import subset
from refine_rebind import isolated_leaf
from refine_resurface import shell_support
from refine_rolling import pieces
from refine_source import ROOT


# This registration uses the surface indices and the pose of the heavy cavalry's original bind.
CONTROLS=[8,30,94,183,156,161,51,144,85]


def observe(clouds):
    guides=[]
    floors=[]
    for cloud in clouds:
        c=cloud[(cloud[:,0]>9)&(cloud[:,0]<21)&(cloud[:,1]<-6)]
        if len(c)<40:raise ValueError("Insufficient foreleg observations")
        floors.append(float(c[(c[:,0]>10)&(c[:,0]<19),2].min()))
        h=c[:,2].min()
        foot=c[c[:,2]<h+8].mean(0)
        spine=[foot]
        for z in np.arange(h+9,h+52,3.):
            group=c[(np.abs(c[:,2]-z)<2.7)&(np.abs(c[:,1]-spine[-1][1])<11)]
            if len(group)<4:
                spine.append(spine[-1]+[0,-1.,3.])
            else:spine.append(np.r_[np.median(group[:,:2],0),z])
        spine=gaussian_filter1d(np.array(spine),.9,axis=0,mode='nearest')
        s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(spine,axis=0),axis=1))]
        guides.append(np.column_stack([np.interp([0,8,17,27,37,48],s,b) for b in spine.T]))
    return np.array(guides),np.array(floors)


def acquire(seq,angle):
    clouds=[]
    lib=native(ROOT)
    for t in range(seq.period):
        volume,off=carve(lib,seq.orbit,seq.masks(t),angle,1.18)
        pts=np.argwhere(volume)[:,::-1]*1.18+off
        clouds.append(pts[(pts[:,2]<91)&(pts[:,1]<0)&(np.abs(pts[:,0])<35)].astype(np.float32))
    return observe(clouds)


def bands(vertices,weights):
    heights=[12,20,28,38,47,54,60]
    z=vertices[:,2]
    selected=weights[:,:4].sum(1)>.0005
    bins=np.array([selected&(z>=lo)&(z<hi) for lo,hi in zip(heights,heights[1:])])
    if bins.sum(1).min()<8:raise ValueError("Missing surface bands")
    return bins


def angular_speed(skin,controls):
    parent=skin.world[:,np.asarray(skin.parents)[controls]]
    local=parent.transpose(0,1,3,2)@skin.world[:,controls]
    steps=local.transpose(0,1,3,2)@np.roll(local,-1,axis=0)
    return float(np.rad2deg(Rotation.from_matrix(steps.reshape(-1,3,3)).magnitude()).max())


def fragments(k,seq,angle,mesh,skin,prior,pairs):
    """Only absorb intersecting, sparsely visible, separately controlled components."""
    parts=pieces(mesh)
    ids=mesh.faces[pairs[:,1:].cpu().numpy(),0]
    remove=[]
    retained=[]
    rows=[]
    for group in parts[1:]:
        data=shell_support(k,seq,angle,mesh,prior[::16],group)
        count=int(np.isin(ids,group).any(1).sum())
        if not count:
            retained.extend(data["pins"])
            continue
        joint=isolated_leaf(skin,group)
        diameter=float(np.linalg.norm(np.ptp(mesh.vertices[group],axis=0)))
        if not (len(group)<=32 and diameter<=8. and len(data["pins"])<=data["background"]
                and len(data["visible"])<=seq.period*32):raise ValueError("Visible detached detail")
        remove.append(group)
        rows.append(dict(joint=joint,vertices=len(group),diameter_px=diameter,contacts=count,
                         protected=len(data["pins"]),visible=len(data["visible"]),background=data["background"]))
    if not remove:raise ValueError("Missing crossing component")
    union=np.concatenate(remove)
    support=shell_support(k,seq,angle,mesh,prior[::16],union)
    coverage=len(support["pins"])
    count=int(np.isin(ids,union).any(1).sum())
    if not (0<coverage<=support["background"] and 0<count<len(pairs)
            and len(union)<=64 and len(support["visible"])<=seq.period*32):
        raise ValueError("Check merged visibility")
    # Keep the patch centred on the component with the greatest visible area.
    primary=int(np.argmax([r["visible"] for r in rows]))
    support["positions"]=shell_support(k,seq,angle,mesh,prior[::16],remove[primary])["positions"]
    support["pins"].extend(retained)
    if len(support["pins"])>.03*seq.period*32:raise ValueError("Too many independent details")
    support.update(vertices=union.tolist(),joint=rows[primary]["joint"],samples=len(prior),contacts=count,
                   diameter_px=max(r["diameter_px"] for r in rows))
    return remove,support,dict(merged=rows,retained=len(retained),replaced=coverage)


def refit(seq,angle,mesh,skin,tick,src):
    if (src.name!="heavy_cavalry" or seq.period!=30 or
            [skin.parents[j] for j in CONTROLS]!=[7,8,8,94,51,95,17,51,51]):
        raise ValueError("This foreleg registration requires the corresponding surface rig")
    k=Kernels()
    prior=replay(gpu(mesh.vertices),skin)
    pairs=detect(k,prior,gpu(mesh.faces,torch.int32))
    remove,detail,stats=fragments(k,seq,angle,mesh,skin,prior,pairs)
    keep=~np.isin(np.arange(len(mesh.vertices)),np.concatenate(remove))
    problem=Articulation(mesh,skin,CONTROLS,prior)
    ids=bands(mesh.vertices,problem.weights)
    key=sha(src/"walk.glb")
    cache=ROOT/"hoof"/(key+".npz")
    if not cache.is_file():
        from refine_hoof_fit import fit
        goals,target=acquire(seq,angle)
        fit(cache,key,seq,angle,mesh,problem,remove,ids,goals,target,tick)
    with np.load(cache,allow_pickle=False) as pack:
        if str(pack["source"])!=key or pack["centers"].tolist()!=CONTROLS:raise ValueError("Different source")
        goals=pack["goals"]
        target=pack["target"]
        delta,rot=gpu(pack["delta"]),gpu(pack["rot"])
        weights=pack["weights"]
    if (goals.shape!=(seq.period,6,3) or target.shape!=(seq.period,) or
            delta.shape!=rot.shape or delta.shape!=(seq.period,len(CONTROLS),3)):
        raise ValueError("Inconsistent control cache")
    updated=problem.export(delta,rot)
    error=float((problem.dense(delta,rot)-replay(gpu(mesh.vertices),updated)).abs().max())
    if not error<=.001:raise ValueError("Intermediate transformation error")
    base,rig=subset(mesh,updated,remove)
    if (weights.shape!=rig.weights.shape or np.min(weights)<0 or
            not np.allclose(weights.sum(1),1.,rtol=0.,atol=.00001)):raise ValueError("Invalid skin")
    deviation=np.abs(weights-rig.weights)
    rig=replace(rig,weights=weights)
    new=replay(gpu(base.vertices),rig)
    old=prior[:,keep].contiguous()
    active=torch.where((new-old).norm(dim=2).amax(0)>.0005)[0]
    if len(detect(k,torch.cat([new,gpu(base.vertices)[None]]),gpu(base.faces,torch.int32))):
        raise ValueError("Remaining contact")
    stats.update(metrics(base,old,new,active))
    a,b=stats["before"],stats["after"]
    # A true change in leg direction can exceed 90 degrees relative to the old,
    # retracted pose. Test temporal orientation and area against the bind triangles.
    def areas(x):
        i,j,h=gpu(base.faces,torch.long).T
        return torch.linalg.cross(x[:,j]-x[:,i],x[:,h]-x[:,i]).norm(dim=2)
    rest=areas(gpu(base.vertices)[None])
    for frames,row,bones in ((old,a,skin),(new,b,rig)):
        row["area_ratio"]=float((areas(frames)/rest).min())
        row["angular_step"]=angular_speed(bones,CONTROLS)
        row["peak_speed"]=float((frames-frames.roll(-1,0)).norm(dim=2).max()*16)
        row["peak_change"]=float((frames.roll(1,0)+frames.roll(-1,0)-frames*2).norm(dim=2).max()*16)
    if not (b["area_ratio"]>.1 and b["compression"]>=a["compression"] and b["stretch"]<=a["stretch"]
            and b["strain"]<=a["strain"] and not b["reversals"] and b["angular_step"]<90.
            and b["peak_change"]<a["peak_change"] and b["peak_speed"]<a["peak_speed"]):
        raise ValueError("Unstable motion")
    stats.update(controls=CONTROLS,contacts=len(pairs),affected=len(active),body_vertices=len(base.vertices),
                 weight_max=float(deviation.max()),weight_count=int((deviation.max(1)>.0001).sum()),
                 interpolation_px=error,cache=sha(cache))
    tick(("foreleg",stats))
    track=dict(controls=CONTROLS,delta=delta.tolist(),rot=rot.tolist(),source=key)
    detail.update(track=track,hoof=stats,goals=goals,target=target,landmarks=mesh.vertices[ids[0]])
    return base,base,rig,detail


def verify_hoof(seq,angle,before,after,detail):
    """Measure the exported foot at the same anatomical vertices and in local image space."""
    from night_review import playback,pairs
    from rig_gltf import read_mesh
    stats=detail["hoof"]
    scale=seq.orbit.meters_per_pixel
    original,changed=playback(before),playback(after)
    for path,clip,side in ((before,original,"before"),(after,changed,"after")):
        dist,index=cKDTree(read_mesh(path)[0]/scale).query(detail["landmarks"])
        if dist.max()>.0004 or len(set(index))!=len(index):raise ValueError("Missing hoof landmarks")
        foot=clip[0][:,index]/scale
        residual=np.abs(foot[:,:,2].min(1)-detail["target"])
        stats[side].update(height_mae=float(residual.mean()),height_max=float(residual.max()),
                           heights=foot[:,:,2].min(1).tolist())
    stats.update(reference=detail["target"].tolist(),landmarks=len(detail["landmarks"]),radius=13,
                 frames=seq.period,views=32)
    counts=np.zeros((2,2),dtype=np.int64)
    lib=native(ROOT)
    for d in range(32):
        goal=detail["goals"][:,0]@seq.orbit.basis(d,angle).T
        centers=np.rint(goal[:,:2]+seq.orbit.anchor).astype(int)
        for t,((src,a),(_,b)) in enumerate(zip(pairs(lib,seq,original,angle,d),pairs(lib,seq,changed,angle,d))):
            x,y=centers[t]
            ref,left,right=[np.asarray(z)[max(0,y-13):y+14,max(0,x-13):x+14,3]>127 for z in (src,a,b)]
            for j,mask in enumerate((left,right)):
                counts[j]+=np.array([(mask&ref).sum(),(mask|ref).sum()])
    for side,(hit,union) in zip(("before","after"),counts.tolist()):
        stats[side].update(hit=hit,union=union,iou=hit/union)
    return stats