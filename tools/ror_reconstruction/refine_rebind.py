"""Translate a tiny rigid component only around isolated contact times."""
from dataclasses import replace
import numpy as np
import torch

from refine_contact import detect
from refine_contours import Kernels,gpu
from refine_islands import evidence
from refine_rolling import pieces
from refine_subframe import affine,subposes
from rig_gltf import TO_GLTF,accessor,read_glb,save_glb


def influence(count,times,width=2.75):
    """Periodic raised cosine with its peak at each problem sample."""
    times=np.sort(np.asarray(times)%count)
    gaps=np.diff(np.r_[times,times[0]+count])
    start=times[(gaps.argmax()+1)%len(times)]
    span=count-gaps.max()
    phase=(np.arange(count)-start)%count
    t=np.arange(count)[:,None]-times[None]
    distance=np.abs((t+.5*count)%count-.5*count).min(1)
    if span<count/3.:distance[phase<=span]=0.
    return .5+.5*np.cos(np.minimum(1.,distance/width)*np.pi)


def direction_set(count=48):
    index=np.arange(count)
    z=1.-2.*(index+.5)/count
    angle=index*np.pi*(3.-np.sqrt(5.))
    r=np.sqrt(1.-z*z)
    return np.vstack([np.eye(3),-np.eye(3),np.column_stack([r*np.cos(angle),r*np.sin(angle),z])])


def save_track(src,dest,scale,skin,info):
    tree,raw=read_glb(src)
    data=bytearray(raw)
    node=info["joint"]
    parent=skin.parents[node]
    rig,=tree["skins"]
    clip,=tree["animations"]
    entry,=[c for c in clip["channels"] if c["target"]==dict(node=rig["joints"][node],path="translation")]
    sampler=clip["samplers"][entry["sampler"]]
    if sampler.get("interpolation","LINEAR")!="LINEAR":raise ValueError("Invalid timeline")
    if sum(clip["samplers"][c["sampler"]]["output"]==sampler["output"] for c in clip["channels"])!=1:
        raise ValueError("Shared translation data")
    track=accessor(tree,data,sampler["output"])
    inv=accessor(tree,data,rig["inverseBindMatrices"]).reshape(-1,4,4).transpose(0,2,1)
    basis=TO_GLTF.T@inv[parent,:3,:3].T
    offset=np.asarray(info["local_delta"])
    if offset.shape!=(len(track)-1,3) or track.shape[1]!=3 or not np.isfinite(offset).all():
        raise ValueError("Key count mismatch")
    track[:-1]+=offset@basis*scale
    track[-1]=track[0]
    save_glb(tree,data,dest)


def isolated_leaf(skin,verts):
    j=int(skin.ids[verts[0],0])
    affected=np.where((skin.ids==j)&(skin.weights>0))[0]
    if (j==0 or j in skin.parents or not skin.names[j].startswith("Surface.")
            or not np.array_equal(np.sort(verts),np.sort(affected))
            or not np.all(skin.ids[verts,0]==j) or not np.allclose(skin.weights[verts,0],1.)):
        raise ValueError("The chosen joint is not dedicated to this fragment")
    return j


def local_masks(k,seq,angle,mesh,xyz,s,width=24):
    """Reuse the actual z-buffer of the rest of the model around this small shell."""
    o=seq.orbit
    n,size=len(mesh.vertices),o.canvas_size
    main=gpu(mesh.faces[~np.isin(mesh.faces[:,0],s)],torch.int32)
    shell=mesh.faces[np.isin(mesh.faces[:,0],s)]
    index=np.full(n,-1)
    index[s]=np.arange(len(s))
    detail=gpu(index[shell],torch.int32)
    cams=gpu(np.stack([np.column_stack([o.basis(d,angle),[*o.anchor,0]]) for d in range(32)]))
    projected=torch.empty((1,32,n,3),device=xyz.device)
    depth=torch.zeros((32,size,size),device=xyz.device,dtype=torch.int32)
    centres=[]
    front=[]
    targets=[]
    for p,vertices in enumerate(xyz[::16]):
        k.call("project",n,32,1,vertices,cams,projected,n)
        depth.zero_()
        k.call("depth",len(main),32,1,projected,main,depth,n,len(main),size)
        ref=gpu(np.stack([np.asarray(seq.frame(d,p).getchannel("A")) for d in range(32)]))>127
        small=projected[0,:,s].clone()
        origin=small[:,:,:2].mean(1).round().long()-width//2
        origin=origin.clamp(0,size-width)
        small[:,:,:2]-=origin[:,None]
        centres.append(small)
        x,y=origin.T
        d=torch.arange(32,device=xyz.device)[:,None,None]
        r=torch.arange(width,device=xyz.device)
        crop=(d,y[:,None,None]+r[None,:,None],x[:,None,None]+r[None,None,:])
        front.append(depth[crop]==0)
        targets.append(ref[crop])
    free=torch.stack(front)
    goal=torch.stack(targets)
    patch=torch.stack(centres)
    fragment=torch.zeros_like(free,dtype=torch.int32)
    def draw(shift):
        moved=patch.clone()
        if shift.ndim==2:shift=shift[:,None]
        moved[:,:,:,:2]+=(shift@cams[:,:2,:3].flatten(0,1).T).reshape(len(shift),-1,32,2).transpose(1,2)
        if moved[...,:2].max()>=width-1 or moved[...,:2].min()<=0:raise ValueError("Guard crop exceeded")
        fragment.zero_()
        k.call("depth",len(detail),32,len(xyz)//16,moved,detail,fragment,len(s),len(detail),width)
        return free&(fragment!=0)
    original=draw(torch.zeros((len(xyz)//16,3),device=xyz.device))
    def compare(shift):
        alt=draw(shift)
        return (int((original&goal&~alt).sum()),(alt&~goal&~original).sum((1,2,3)),int((original&~goal&~alt).sum()))
    return compare


def neighbourhood(xyz,faces,s,margin=1.51):
    """Prune triangles by exact swept AABB per sample for the translation search."""
    original=xyz[:,s]
    lo=original.amin(1,keepdim=True)-margin
    hi=original.amax(1,keepdim=True)+margin
    near=torch.zeros(len(faces),device=xyz.device,dtype=torch.bool)
    for i in range(0,len(xyz),24):
        cut=slice(i,i+24)
        points=xyz[cut][:,faces.long()]
        near|=((points.amax(2)>=lo[cut])&(points.amin(2)<=hi[cut])).all(-1).any(0)
    index,tri=torch.unique(faces[near].long(),return_inverse=True)
    return xyz[:,index].contiguous(),tri.int().contiguous(),torch.searchsorted(index,s)


def displacement(local,rotation):
    """Interpolate key translations before rotating in the moving parent basis."""
    u=torch.arange(16,device=rotation.device)[None,:,None]/16
    step=local[:,None]*(1-u)+local.roll(-1,0)[:,None]*u
    return (rotation@step.reshape(-1,3,1))[...,0]


def smoothness(controls):
    return float((controls.roll(-1,0)+controls.roll(1,0)-2*controls).norm(dim=1).max())


@torch.no_grad()
def retime(seq,angle,mesh,skin,tick):
    k=Kernels()
    field=affine(skin,16)
    v=gpu(mesh.vertices)
    f=gpu(mesh.faces,torch.int32)
    xyz=((field[...,:3]@v[None,:,:,None])[...,0]+field[...,3]).contiguous()
    if len(detect(k,v[None].contiguous(),f)):raise ValueError("Repair rest contacts first")
    hits=detect(k,xyz,f).cpu().numpy()
    if not len(hits):raise ValueError("No crossing")
    ids=mesh.faces[hits[:,1:],0]
    candidates=[s for s in pieces(mesh)[1:] if len(s)<=64 and (np.isin(ids,s).sum(1)==1).all()
                and np.linalg.norm(np.ptp(mesh.vertices[s],axis=0))<=8.]
    if len(candidates)!=1:raise ValueError("No unique small component")
    s=candidates[0]
    joint=isolated_leaf(skin,s)
    parent=skin.parents[joint]
    n=len(skin.world)
    samples=np.unique(hits[:,0])
    if len(samples)>n*2:raise ValueError("Needs a different motion fit")
    ref=evidence(seq,angle,mesh,skin,[s])[0]
    rotation=gpu(subposes(skin,16)[0][:,parent])
    index=gpu(s,torch.long)
    keys=gpu(samples,torch.long)
    near,faces,part=neighbourhood(xyz,f,index)
    original=near[:,part]
    affected=near[keys].contiguous()
    compare=local_masks(k,seq,angle,mesh,xyz,s)
    tick(("neighbourhood",len(faces),len(f)))
    tested=0
    best=None

    def consider(local):
        nonlocal best,tested
        tested+=1
        level=float(local.norm(dim=1).max())
        if level>1.5:return
        step=displacement(local,rotation)
        controls=step[::16]
        accel=smoothness(controls)
        if accel>.65:return
        if len(detect(k,affected.index_copy(1,part,original[keys]+step[keys,None]),faces,16384)):return
        if len(detect(k,near.index_copy(1,part,original+step[:,None]),faces)):return
        loss,added,removed=compare(controls)
        if loss:return
        quality=(int(added.sum())-removed,level,accel)
        if best is None or quality<best[0]:
            phases=torch.where(added>0)[0].tolist()
            best=quality,local,phases
            tick(("protected",quality,tested,phases))

    dirs=gpu(direction_set(220))
    for level in (.15,.35,.55,.75,.9,.97,1.05,1.15,1.25,1.4):
        gate=gpu(influence(n,samples/16.,width=max(2.4,2.52*np.sqrt(level))))
        for vec in dirs:
            consider(gate[:,None]*level*vec)
        if best and best[0][0]<=0:break
        if best and best[0][0]<=2:
            for magnitude in (.03,.08,.15,.25,.35,.5):
                if best[0][0]<=0:break
                for p in best[2]:
                    base=best[1]
                    for vec in dirs:
                        candidate=base.clone()
                        candidate[p]+=vec*magnitude
                        consider(candidate)
                        if best[0][0]<=0:break
        if best and best[0][0]<=0:break
    if best is None:raise ValueError(f"No safe rigid adjustment among {tested} candidates")
    (increase,level,accel),value,_=best
    step=displacement(value,rotation)
    moved=xyz.index_copy(1,index,xyz[:,index]+step[:,None])
    if len(detect(k,moved,f)):raise ValueError("Full mesh has contacts")
    local=value.cpu().numpy()
    new=replace(skin,pos=skin.pos.copy())
    new.pos[:,joint]+=(skin.world[:,parent]@local[...,None])[...,0]
    report=evidence(seq,angle,mesh,new,[s])[0]
    tick(("projection",ref,report))
    lost,added,removed=compare(step[::16])
    if lost or int(added.sum())!=removed+increase:raise ValueError("Local mask changed")
    if report["supported"]<ref["supported"] or report["background"]>ref["background"]:
        raise ValueError("Local mask mismatch")
    info=dict(vertices=s.tolist(),joint=joint,samples=len(xyz),maximum_px=level,
              acceleration_px=accel,prior_contacts=len(hits),times=samples.tolist(),
              local_delta=local.tolist(),before=ref,after=report,candidates=tested,lost_pixels=lost)
    return new,info