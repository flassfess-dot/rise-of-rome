"""Evaluate rocking motion measured from the rigid body's appearance on 24 views."""
import argparse
import time

import numpy as np
import torch

from night_worker import save,sha
from refine_action_track import ROTATION_SCALE,accepted
from refine_asset_diagnose import entries
from refine_cart_views import light
from refine_contours import Kernels,edge_faces,gpu
from refine_correct import corrections,poses,schedule
from refine_fit import Skin
from refine_guard_correct import triangle_ratios
from refine_impact import sweep,split_rigid
from refine_pitch_glb import carry,orientation
from refine_polish import load_surface
from refine_rolling import controls
from refine_silhouette_fit import read
from refine_source import ASSETS,PixelCentre,discover,output_folder
from refine_subframe import affine

# Fraction of observed pitch and the vertical transition from hips to shoulders
# in registered pixel units. The two high-sided bodies share the transition.
SETTINGS={"chariot_archer":(.93,120.,166.),"chariot":(.89,126.,153.),
          "scythed_chariot":(.87,126.,153.)}


def curve(root,name,gain):
    rec=read(root/"registration.json")
    pose=rec["actions"]["walk"]
    rows=np.array(pose["rows"])
    if (pose["accepted"]!=45 or rows.shape!=(45,15) or accepted(rows[:,12:])!=45
            or rec["rotation_scale"]!=ROTATION_SCALE or rec["held"]!=list(range(2,32,4))
            or sha(root/"registration.json")!=read(root/"body.json")["files"]["registration.json"]):
        raise ValueError("Check pose registration")
    key=rows[:,3]/ROTATION_SCALE
    angle=gain*(key-key.mean())
    if (not 0.<gain<=1. or abs(angle).max()>.035 or not np.isfinite(angle).all()
            or np.ptp(angle)<.01 or name!=root.name):raise ValueError("Check angle in radians")
    return angle


def target_weights(vertices,tags,weights,z0,z1):
    def ease(t):
        f=np.clip(t,0.,1.)
        return f*f*(3.-2.*f)
    if not z0<z1:raise ValueError("Invalid shoulder interval")
    out=weights.copy()
    driver=tags=="Driver"
    out[driver]=ease((z1-vertices[driver,2])/(z1-z0))
    hitch=tags=="Hitch"
    # Preserve the measured horse anchor and follow the deck at the rear.
    out[hitch]=np.maximum(weights[hitch],ease((vertices[hitch,1]+8.)/28.))
    if np.any(tags=="Drawbar"):
        # The long centre pole has to clear both horses. Keep the pole
        # stationary, blend along the short connector to the moving frame.
        out[tags=="Drawbar"]=0.
        out[hitch]=ease((vertices[hitch,1]+10.)/42.)
    return out


def evaluate(A,v,w,q):
    b=(A[...,:3]@v[None,:,:,None])[...,0]+A[...,3]
    return poses(A,b,w,q).contiguous()


def retime(skin,angle):
    frame=skin.names.index("Detail.Frame")
    axle=controls(skin)
    pivot=skin.joints[axle].mean(0)
    if (skin.parents[frame]!=0 or frame in skin.parents
            or np.max(abs(skin.pos[:,axle]-skin.joints[axle]))>.001):
        raise ValueError("Unexpected axle or hierarchy")
    skin.world[:,frame],skin.pos[:,frame]=carry(skin.world[:,frame],skin.pos[:,frame],pivot,angle)
    return frame,pivot


@torch.no_grad()
def transition(mesh,old,new,tag,pack,angle,z0,z1):
    idx,pivot=retime(new,angle)
    v=gpu(mesh.vertices)
    q=gpu(pack["shape"])
    w=gpu(pack["weights"])
    before=evaluate(affine(old,1),v,w,q)
    if np.max(abs(before.cpu().numpy()-pack["points"]))>.0001:raise ValueError("Different source poses")
    field=affine(new,1).contiguous()
    now=evaluate(field,v,w,q)
    alpha=(old.weights*(old.ids==idx)).sum(1)
    wish=target_weights(mesh.vertices,tag,alpha,z0,z1)
    active=np.isin(tag,["Driver","Hitch","Drawbar"])&~(((alpha==1.)&(wish==1.))|((alpha==0.)&(wish==0.)))
    # Fit only the discrepancy of the shoulder and harness transition in
    # the existing pre-skin time basis. Each rigid part keeps its own shape.
    flow=gpu(orientation(angle)-np.eye(3))@(before-gpu(pivot)).transpose(1,2)
    target=before+flow.transpose(1,2)*gpu(wish)[None,:,None]
    desired=(field[...,:3].transpose(-1,-2)@(target-now)[...,None])[...,0]
    change=corrections(gpu(np.linalg.pinv(pack["weights"])),desired)*gpu(active)[None,:,None]
    candidate=q+change
    if not torch.equal(q[:,~active],candidate[:,~active]):
        raise ValueError("Touched a fixed surface")
    points=evaluate(field,v,w,candidate)
    actual=points-before
    still=np.isin(tag,["Wheel.L","Wheel.R","Horse","Horse.L","Horse.R","Hubs"])
    if not torch.equal(points[:,still],before[:,still]):raise ValueError("Moved the wheels or horses")
    pole=tag=="Drawbar"
    residual=float(actual[:,pole].norm(dim=2).max()) if pole.any() else 0.
    if residual>.012:raise ValueError(f"Unstable pole {residual}")
    summary=dict(pole_px=residual,changed=int(active.sum()),maximum_px=float(change.norm(dim=2).max()),
        shift_px=float(actual.norm(dim=2).max()),
        second_px=float((actual.roll(1,0)+actual.roll(-1,0)-2.*actual).norm(dim=2).max()))
    return candidate.cpu().numpy(),points.cpu().numpy(),pivot,idx,summary


@torch.no_grad()
def metric(mesh,old,new,source,solution):
    f=gpu(mesh.faces,torch.long)
    e=gpu(edge_faces(mesh.faces)[:,:2],torch.long)
    v=gpu(mesh.vertices)
    w=gpu(schedule(45,len(source),16))
    def positions(skin,q):
        field=affine(skin,16)
        parts=[]
        for i in range(0,len(field),32):
            parts.append(evaluate(field[i:i+32],v,w[i:i+32],gpu(q)))
        return torch.cat(parts)
    before=positions(old,source)
    after=positions(new,solution)
    extrema=[]
    for j in range(0,len(w),20):
        area,ratio=triangle_ratios(before[j:j+20],after[j:j+20],f,e)
        extrema.append((float(area.min()),float(ratio.min()),float(ratio.max())))
    a,b,c=np.array(extrema).T
    return dict(area_min=float(a.min()),edge_min=float(b.min()),edge_max=float(c.max()),samples=len(w))


def lip(vertices):
    """Set down both sides of the raised front lip. Do not bend the hand or railing."""
    from refine_pitch_wall import wall
    x=vertices[:,0]
    h=wall(vertices)[0].sum(1)
    t=np.clip((18.-abs(abs(x)-27.))/11.,0.,1.)
    out=np.zeros_like(vertices)
    out[:,2]=-.38*h*t*t*(3.-2.*t)
    return out


def proposed_wall(src,base,tag,profile):
    name=src.name
    if name=="chariot_archer":return lip(base[tag=="Body"])
    folder=output_folder(profile,name)
    proof=read(folder/"wall.json")
    if proof["source"]!=sha(src/"result.json") or proof["offset"]!=sha(folder/"wall.npz"):
        raise ValueError("Check body registration")
    with np.load(folder/"wall.npz") as p:shift=p["offset"]
    if (shift.shape!=(int((tag=="Body").sum()),3) or np.linalg.norm(shift,axis=1).max()>4. or
            not np.isfinite(shift).all() or np.any(shift[base[tag=="Body",2]<55.]!=0.)):
        raise ValueError("Unexpected wall change")
    return shift


def confirm(mesh,skin,q,hits,j):
    """Separate spurious near-coplanar hits at their actual interpolated poses."""
    from refine_impact import at_times
    from refine_silhouette_basis import separating_margin
    rigid=np.flatnonzero((skin.ids[:,0]==j)&(skin.weights[:,0]==1.)&np.all(q==0.,axis=(0,2)))
    active,times=split_rigid(mesh,skin,q,hits,rigid if len(rigid) else None)
    if not len(active):return active,times,None
    # For moving vertices rest space proves nothing. Evaluate the original
    # pair in double precision at 17 substeps centred on the reported time.
    period=len(skin.world)
    coeff=schedule(period,len(q),1024)
    gap=[]
    for start in range(0,len(active),32):
        block=active[start:start+32]
        sample=(block[:,0,None]*8+np.arange(-8,9))%(period*1024)
        ix=np.repeat(mesh.faces[block[:,1:]].reshape(-1,6),17,axis=0)
        t=sample.ravel()
        mat=at_times(skin,t,1024)
        field=(mat[np.arange(len(t))[:,None,None],skin.ids[ix]]*skin.weights[ix][...,None,None]).sum(2)
        offset=np.einsum("nk,knvc->nvc",coeff[t],q[:,ix])
        pts=(field[...,:3]@(mesh.vertices[ix]+offset)[...,None])[...,0]+field[...,3]
        gap.extend(separating_margin(pts[:,:3],pts[:,3:]).reshape(-1,17).min(1))
    gap=np.asarray(gap)
    proven=np.isfinite(gap)&(gap>.01)
    replay=np.union1d(np.asarray(times,int),active[proven,0]).tolist()
    report=dict(count=int(proven.sum()),minimum=float(gap[proven].min()) if np.any(proven) else None,
                local=int(proven.sum())*17)
    return active[~proven],replay,report


def polish(seq,mesh,skin,pack,tag,steps,new,q0,xyz0,theta,interval,off):
    from refine_silhouette_fit import optimize,editable
    from refine_guard_correct import guard
    def log(*args):print(seq.unit.name,*args,flush=True)
    seed=pack["shape"]
    fixed=~editable(mesh.vertices,pack["points"],seed,tag)
    fixed|=np.any(q0!=seed,axis=(0,2))
    fixed|=np.any((skin.ids==skin.names.index("Detail.Frame"))&(skin.weights!=0.),axis=1)
    if seq.unit.name=="chariot_archer":
        # The harness sweeps close to two rail struts at mid-cycle.
        x,y,z=mesh.vertices.T
        fixed|=(tag=="Horse")&(np.abs(x)<29.)&(np.abs(y+11.)<9.)&(np.abs(z-100.)<16.)
    candidate,history,best,k=optimize(seq,mesh,new,q0,pack["weights"],xyz0,~fixed,
                                     steps,.45,log,target=pack["points"],margin=.00026)
    proposal=seed.copy()
    proposal[:,~fixed]=candidate[:,~fixed]
    torch.cuda.empty_cache()
    from refine_guard_correct import soften
    import copy
    # Guard the unchanged reference, then also the moving assembly. Restoring
    # only a few vertices may strain neighbours, so re-check after each repair.
    cache=[]
    limit=.4502
    for attempt in range(10):
        q,xyz,checks=guard(mesh,skin,proposal,log,reference=seed,gradual=True,pinned=fixed)
        if not np.array_equal(q[:,fixed],seed[:,fixed]):raise ValueError("Check pinned controls")
        excess=np.flatnonzero(np.max(np.linalg.norm(q-seed,axis=2),axis=0)>limit)
        stage=dict(pack,shape=q,points=xyz)
        if not len(excess):
            trial=copy.deepcopy(skin)
            corrected,_,_,j,_=combine(mesh,skin,trial,tag,stage,theta,interval,off)
            torch.cuda.empty_cache()
            hits=sweep(k,mesh,trial,corrected,128)
            active,_,_=confirm(mesh,trial,corrected,hits,j)
            if not len(active):
                break
            excess=np.unique(mesh.faces[active[:,1:]])
            log("dense contacts",len(active),len(excess))
        mask=np.zeros(len(fixed),bool)
        mask[excess]=True
        if attempt>2:mask[np.unique(mesh.faces[mask[mesh.faces].any(1)])]=True
        cache.append(int(mask.sum()))
        log("restoring",attempt,len(excess),int((mask&~fixed).sum()))
        if not (mask&~fixed).any():raise ValueError("Contact between fixed parts")
        falloff=soften(gpu(mesh.faces,torch.long),gpu(mask,torch.bool),6).cpu().numpy()
        fixed|=mask
        proposal=seed+(q-seed)*falloff[None,:,None]
    else:raise ValueError("Contacts or unbounded shifts remain")
    return stage,dict(steps=steps,best=best,history=history,checks=checks,recovery=cache,
                      max_change=float(np.linalg.norm(q-seed,axis=2).max()))


def combine(mesh,old,new,tag,pack,theta,interval,off):
    if not np.any(theta):
        j=old.names.index("Detail.Frame")
        q=pack["shape"].copy()
        pivot=old.joints[controls(old)].mean(0)
        change={}
    else:
        q,_,pivot,j,change=transition(mesh,old,new,tag,pack,theta,*interval)
    # Use the partition of unity of the time basis to carry one constant
    # adjustment of the entire upper lip through every interpolated pose.
    selected=tag=="Body"
    if np.any(q[:,selected]) or not np.allclose(pack["weights"].sum(1),1.,rtol=0.,atol=1.e-8):
        raise ValueError("Expected rigid surfaces")
    q[:,selected]=off
    pts=evaluate(affine(new,1).contiguous(),gpu(mesh.vertices),gpu(pack["weights"]),gpu(q))
    change["body"]=float(np.linalg.norm(off,axis=1).max())
    return q,pts.cpu().numpy(),pivot,j,change


def run(batch,actions,output,name,profile=None,steps=160,wall_fraction=1.):
    gain,z0,z1=SETTINGS[name]
    row=next(r for r in entries(batch)[1] if r[0]==name)
    root=output_folder(row[1],name)
    reference=read(root/"result.json")
    if row[-1]!=reference["files"]["assembly.glb"] or any(sha(root/f)!=h for f,h in reference["files"].items()):
        raise ValueError("Check prior assembly")
    src=output_folder(reference["rig"],name)
    dest=output_folder(output,name)
    body=output_folder(actions,name)
    if dest.exists():raise FileExistsError(dest)
    theta=curve(body,name,gain)
    with np.load(root/"correction.npz") as p:pack=dict(p)
    with np.load(root/"standing.npz") as p:tag=p["roles"]
    mesh=load_surface(src,float(pack["scale"]))
    if np.any(tag=="Drawbar"):
        # Avoid unrepresentable high frequencies in the inverse pole motion.
        w=pack["weights"].astype(float)
        theta=w@np.linalg.lstsq(w,theta,rcond=None)[0]
    if not np.array_equal(mesh.vertices,pack["base"]):raise ValueError("Check vertex order")
    import copy
    old=Skin.load(src/"skin.npz")
    new=copy.deepcopy(old)
    start=time.monotonic()
    tuning=None
    if profile:
        seq=PixelCentre(discover(ASSETS)[name])
        z0,z1=70.,110.
        if name!="chariot_archer":
            gain=0.
            theta=np.zeros_like(theta)
        if not 0.<wall_fraction<=1.:raise ValueError('Check wall fraction')
        if name=='chariot_archer' and wall_fraction!=1.:raise ValueError('Fixed clearance near the hand')
        off=wall_fraction*proposed_wall(root,mesh.vertices,tag,profile)
        q0,xyz0,pivot,j,change=combine(mesh,old,new,tag,pack,theta,(z0,z1),off)
        pack,tuning=polish(seq,mesh,old,pack,tag,steps,new,q0,xyz0,theta,(z0,z1),off)
        new=copy.deepcopy(old)
        q,xyz,pivot,j,change=combine(mesh,old,new,tag,pack,theta,(z0,z1),off)
    else:
        q,xyz,pivot,j,change=transition(mesh,old,new,tag,pack,theta,z0,z1)
    if profile:
        from refine_contours import Silhouettes
        model=Silhouettes(seq,30,mesh)
        before=np.array(read(root/"scores.json")["values"])[:,:,1,0].T
        after=model.forces(gpu(xyz),per_view=True)[1].cpu().numpy()
        print(name,"exact GPU",after.mean(),after.min(),int((after<before).sum()),(after-before).min(),flush=True)
        del model
    print(name,"motion",change,flush=True)
    stats=metric(mesh,old,new,pack["shape"],q)
    print(name,"strain",stats,flush=True)
    if (stats["area_min"]<.43 or stats["edge_min"]<.70 or stats["edge_max"]>1.30
            or not np.isfinite(list(stats.values())+list(change.values())).all()):
        raise ValueError("Invalid metric")
    torch.cuda.empty_cache()
    k=Kernels()
    hits=sweep(k,mesh,new,q,128)
    actual,times,local=confirm(mesh,new,q,hits,j)
    print(name,"samples",len(hits),len(times),"outside rigid",len(actual),flush=True)
    if len(actual):
        from collections import Counter
        pairs=np.sort(tag[mesh.faces[actual[:,1:],0]],axis=1)
        print(Counter(map(tuple,pairs)).most_common(),actual[:8],flush=True)
        raise ValueError("Check external contacts")
    dest.mkdir(parents=True,exist_ok=False)
    np.savez(dest/"correction.npz",base=mesh.vertices,shape=q,weights=pack["weights"],points=xyz,scale=pack["scale"])
    new.save(dest/"skin.npz")
    np.savez(dest/"pitch.npz",angle=theta,pivot=pivot,hits=hits)
    record=dict(name=name,source=row[-1],origin=row[1],rig=reference["rig"],body=sha(body/"registration.json"),
        tuning=tuning,profile=profile,wall_fraction=wall_fraction,joint=j,parameters=[gain,z0,z1],degrees=np.degrees([theta.min(),theta.max()]).tolist(),
        checks=stats,change=change,verify=times,local=local,samples=len(xyz)*128,seconds=time.monotonic()-start,
        files={f.name:sha(f) for f in dest.iterdir()})
    save(dest/"fit.json",record)
    print(name,"ready",record["seconds"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for k in ("batch","actions","output"):parser.add_argument(k)
    parser.add_argument("names",nargs="+",choices=tuple(SETTINGS))
    parser.add_argument("--profile",help="Use the stationary wall fits and the low waist transition")
    parser.add_argument("--steps",type=int,default=160)
    parser.add_argument("--wall-fraction",type=float,default=1.)
    args=parser.parse_args()
    light()
    for name in args.names:run(args.batch,args.actions,args.output,name,args.profile,args.steps,args.wall_fraction)