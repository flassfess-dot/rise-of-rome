"""Separate four wooden wheels and fit a shared rolling motion to their painted faces."""
from dataclasses import replace
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation
import torch
import trimesh

from refine_hull_cut import section,cap
from refine_contours import Silhouettes,gpu,Kernels
from refine_subframe import affine
from refine_contact import detect
from refine_fair import blend_weights


# Lateral, longitudinal and vertical distances in registered source pixels.
HUBS=np.array([[sign*85.,y,34.] for sign in (-1,1) for y in (102.,-100.5)])


def profiles(seq,angle):
    """Measure polar luminance on the four visible wooden faces, with tilt removed."""
    order=np.arange(360)*np.pi/180.
    r=np.arange(8.,30.)[:,None]
    result=[]
    for hub in HUBS:
        d=0 if hub[0]<0 else 16
        origin=seq.orbit.basis(d,angle)[:2]@hub+seq.orbit.anchor-.5
        u=origin[0]+np.sign(hub[0])*np.cos(order)*r
        v=origin[1]-np.cos(np.radians(angle))*np.sin(order)*r
        rows=[]
        for phase in range(seq.period):
            gray=np.asarray(seq.frame(d,phase))[:,:,:3].astype(float).mean(2)
            rows.append(map_coordinates(gray,[v,u],order=1))
        result.append(rows)
    return np.array(result)


def rolling_profile(data):
    signal=data-data.mean(-1,keepdims=True)
    # Search all small integer velocities with sign rather than assuming a turn.
    rates=np.arange(-24,25)
    period=signal.shape[1]
    err=[]
    for rate in rates:
        aligned=np.stack([np.roll(signal[:,p],-p*rate,axis=-1) for p in range(period)],axis=1)
        err.append(aligned.std(1).mean((1,2)))
    best=np.argmin(err,axis=0)
    return dict(speed=rates[best].tolist(),noise=np.min(err,axis=0).tolist(),
                stationary=err[24].tolist(),turns=(rates[best]*period/360.).tolist())


def cuts(mesh,skin,plane=70.23):
    x,y,z=mesh.vertices.T
    outside=(np.abs(y)>56.)&(z<85.)
    margin=np.where(outside,plane-np.abs(x),5.)
    v,f,rig,loops=section(mesh,skin,margin=margin,keep_all=True)
    if len(loops)!=4:raise ValueError(f"{len(loops)} cut loops")
    ordered=[]
    for hub in HUBS:
        order=sorted(loops,key=lambda ids:np.linalg.norm(v[ids].mean(0)-hub))
        loop=order[0]
        if np.max(np.abs(np.abs(v[loop,0])-plane))>.001:raise ValueError("Non-planar section")
        ordered.append(loop)
    if len({l[0] for l in ordered})!=4:raise ValueError("Overlapping wheel sections")
    body=trimesh.Trimesh(v,np.vstack([f]+[cap(v,l) for l in ordered]),process=False)
    if not body.is_volume or body.area_faces.min()<1.e-7:raise ValueError("Invalid caps")
    return body,rig,ordered


def seats(mesh,skin,plane=70.23,inner=58.,seat=53.,taper=.28,fade=53.5,span=18.):
    """Retract only the part under each disc. The four caps have independent carriers."""
    body,rig,loops=cuts(mesh,skin,plane)
    v=body.vertices.copy()
    rig=replace(rig,names=rig.names.copy(),parents=rig.parents.copy())
    for i,hub in enumerate(HUBS):
        sign=np.sign(hub[0])
        x=v[:,0]*sign
        r=np.linalg.norm(v[:,1:]-hub[1:],axis=1)
        zone=np.clip((53.-r)/11.,0.,1.)
        take=(x>seat)&(zone>0.)
        k=np.clip((x[take]-seat)/(plane-seat),0.,1.)
        v[take,0]-=sign*(plane-inner)*k*zone[take]
        v[take,1:]-=(v[take,1:]-hub[1:])*(taper*k*zone[take])[:,None]
        j=len(rig.names)
        rig.names.append(f"Carrier.{i+1}")
        rig.parents.append(0)
        pivot=np.array([inner*sign,*hub[1:]])
        rig.joints=np.vstack([rig.joints,pivot])
        rig.tips=np.vstack([rig.tips,pivot+[4*sign,0,0]])
        rig.world=np.concatenate([rig.world,np.tile(np.eye(3),(len(skin.world),1,1,1))],axis=1)
        rig.pos=np.concatenate([rig.pos,np.tile(pivot,(len(skin.pos),1,1))],axis=1)
        influence=zone*np.clip((x-fade+span)/span,0.,1.)
        influence[loops[i]]=1.
        ids=np.where(influence>0.)[0]
        dense=np.zeros((len(ids),j+1))
        np.add.at(dense,(np.arange(len(ids))[:,None],rig.ids[ids]),rig.weights[ids])
        dense*=1.-influence[ids,None]
        dense[:,j]=influence[ids]
        rig.ids[ids],rig.weights[ids]=blend_weights(dense)
        rig.ids[rig.weights==0.]=0
    body.vertices=v
    if not body.is_volume:raise ValueError("Invalid seats")
    return body,rig


def crossings(m,s):
    k=Kernels()
    field=affine(s,16)
    v=gpu(m.vertices)
    f=gpu(m.faces,torch.int32)
    xyz=((field[...,:3]@v[None,:,:,None])[...,0]+field[...,3]).contiguous()
    rest=detect(k,v[None].contiguous(),f)
    hits=detect(k,xyz,f)
    return rest.cpu().numpy(),hits.cpu().numpy()



def disc(side,phase,count=96,detail=False):
    """Turn a solid wheel with a bevel, raised centre and a pair of wooden battens."""
    r=34.3
    t=np.arange(count)*2.*np.pi/count
    ca,sa=np.cos(t),np.sin(t)
    profile=[(58.65,7.),(58.65,20.),(58.65,32.),(59.,33.7),(60.1,r-.12),(69.,r+.04),
             (78.,r),(81.8,r-.11),(83.,34.),(83.65,33.2),(83.9,32.)]
    profile+=[(83.95,a) for a in (np.arange(31.,6.,-1.) if detail else [26.,21.,17.,12.,8.])]
    profile+=[(84.,6.),(86.7,5.6),(87.95,4.7),(88.45,3.8),(88.75,2.)]
    rings=[]
    for depth,radius in profile:
        x=np.full(count,depth)
        if detail and 6.<radius<32. and depth>83.9:
            y=np.cos(t-phase)*radius
            z=np.sin(t-phase)*radius
            batten=np.minimum(2.-np.abs(np.abs(z)-17.5),26.-np.abs(y))
            x+=2.2*np.clip((batten+.65)/1.3,0.,1.)
        rings.append(np.column_stack([side*(x-70.),radius*ca,radius*sa]))
    n=count*len(rings)
    v=np.vstack([*rings,[side*(58.65-70.),0.,0.],[side*18.85,0.,0.]])
    u=np.arange(n-count)
    y=u//count*count+(u+1)%count
    t=np.arange(count)
    j=(t+1)%count
    f=np.vstack([np.column_stack([u,y,u+count]),np.column_stack([u+count,y,y+count]),
                 np.column_stack([n+0*t,j,t]),np.column_stack([n+1+0*t,t+n-count,j+n-count])])
    mesh=trimesh.Trimesh(v,f if side==1 else f[:,::-1],process=False)
    if not mesh.is_volume or mesh.euler_number!=2:raise ValueError("Invalid wheel")
    return mesh


def assemble(body,skin,bind,rate=12.,detail=True):
    rig=replace(skin,names=skin.names.copy(),parents=skin.parents.copy())
    n=len(skin.pos)
    turn=Rotation.from_euler("x",(np.arange(n)-bind)*rate,degrees=True).as_matrix()
    parts=[body]
    for i,hub in enumerate(HUBS):
        sign=np.sign(hub[0])
        pivot=np.array([70.*sign,hub[1],34.5])
        wheel=disc(sign,np.radians(bind*rate),detail=detail)
        wheel.apply_translation(pivot)
        parts.append(wheel)
        j=len(rig.names)
        rig.names.append(f"Wheel.Drum.{i+1}")
        rig.parents.append(0)
        rig.joints=np.vstack([rig.joints,pivot])
        rig.tips=np.vstack([rig.tips,pivot+[12*sign,0,0]])
        rig.ids=np.vstack([rig.ids,np.tile([j,0,0,0],(len(wheel.vertices),1))])
        rig.weights=np.vstack([rig.weights,np.tile([1.,0.,0.,0.],(len(wheel.vertices),1))])
        rig.world=np.concatenate([rig.world,turn[:,None]],axis=1)
        rig.pos=np.concatenate([rig.pos,np.tile(pivot,(n,1,1))],axis=1)
    return trimesh.util.concatenate(parts),rig


def fit(seq,angle,mesh,skin,steps,tick):
    """Fit the axle centres, face widths and rim radius using the 32-view silhouettes."""
    model=Silhouettes(seq,angle,mesh)
    before=gpu(skin.points(mesh.vertices))
    keys=len(before)
    ids=np.where(skin.ids[:,0]>=len(skin.names)-4)[0]
    if not np.all(skin.weights[ids,0]==1.):raise ValueError("Non-rigid drum")
    index=gpu(ids,torch.long)
    slots=gpu(skin.ids[ids,0]-len(skin.names)+4,torch.long)
    turn=gpu(skin.world[:,-4:])
    centres=gpu(skin.pos[:,-4:])
    coords=gpu(mesh.vertices[ids]-skin.joints[skin.ids[ids,0]])
    side=centres[0,slots,0].sign()
    mix=((side*coords[:,0]+11.35)/25.3).clamp(0,1)
    gap=.65
    profile=torch.zeros((4,3),device=coords.device,requires_grad=True)
    shift=torch.zeros((keys,4,3),device=coords.device,requires_grad=True)
    opt=torch.optim.Adam([profile,shift],lr=.058)
    best=None
    for it in range(steps+1):
        frac=it/steps
        opt.param_groups[0]["lr"]=.055*(1.-.94*frac)
        inner,width,offset=profile[slots].T
        x=coords[:,0]+side*((1.-mix)*inner+mix*width)
        yz=coords[:,1:]*(1.+offset[:,None]/34.3)
        v=torch.column_stack((x,yz))
        world=centres+shift
        pose=(turn[:,slots]@v[None,:,:,None])[...,0]+world[:,slots]
        xyz=before.index_copy(1,index,pose.detach())
        grad,score=model.forces(xyz,limit=3.,fine=1.+2.45*frac,per_view=True)
        if it%10==0 or it==steps:
            if it%50==0 or it==steps:tick((it,float(score.mean()),float(score.min()),float(score[:,[0,16]].mean())))
            if best is None or float(score.mean())>best[0]:
                best=float(score.mean()),profile.detach().clone(),shift.detach().clone(),v.detach().clone()
        if it==steps:break
        acc=(shift.roll(1,0)+shift.roll(-1,0)-2.*shift)
        side_dx=shift[:,:,0]*centres[0,:,0].sign()
        smooth=(shift.roll(-1,0)-shift)
        penalty=(.22*acc.square().sum()+.10*smooth.square().sum()+.02*shift.square().sum()+
                 .08*profile.square().sum()+2.*(.25-gap-side_dx-profile[:,0]).relu().square().sum())
        opt.zero_grad(set_to_none=True)
        torch.autograd.backward((pose,penalty),(grad[:,index],torch.ones_like(penalty)))
        opt.step()
        with torch.no_grad():
            profile.clamp_(-3.,3.)
            shift.clamp_(-3.,3.)
            profile[:,0].clamp_(min=-.35)
            x=shift[:,:,0]*centres[0,:,0].sign()
            shift[:,:,0]=centres[0,:,0].sign()*torch.maximum(x,-.45-profile[:,0])
    score,p,w,coords=best
    fresh=mesh.copy()
    fresh.vertices[ids]=coords.cpu().numpy()+skin.joints[skin.ids[ids,0]]
    updated=replace(skin,pos=skin.pos.copy())
    updated.pos[:,-4:]+=w.cpu().numpy()
    tick(("fitted",score,np.round(p.cpu().numpy(),3),np.round(w.mean(0).cpu().numpy(),2),
          np.round(w.std(0).cpu().numpy(),2)))
    return fresh,updated


def profile_report(seq,angle,parent,dest):
    """Compare the rotating face patterns, independently of the binary silhouettes."""
    from night_review import playback,pairs
    from night_hull import native
    from night_worker import sha
    from refine_source import ROOT
    lib=native(ROOT)
    data=profiles(seq,angle)
    result=dict(source=rolling_profile(data))
    for label,folder in (("before",parent),("after",dest)):
        glb=folder/"walk.glb"
        clip=playback(glb)
        frames={d:[b for _,b in pairs(lib,seq,clip,angle,d)] for d in (0,16)}
        class Source:
            period=seq.period
            orbit=seq.orbit
            def frame(self,d,p):return frames[d][p]
        actual=profiles(Source(),angle)
        result[label]=dict(**rolling_profile(actual),mae=np.abs(actual-data).mean((1,2,3)).tolist(),
                           glb=sha(glb))
    return result


def trial(parent,version,steps=270):
    from night_hull import native
    from night_worker import save,sha
    from refine_export import export
    from refine_fit import Skin
    from refine_polish import load_surface,validate_parent
    from refine_subframe import repair
    from refine_source import discover,ASSETS,PixelCentre,output_folder,ROOT
    from refine_shape import previous
    from refine_suite import verified,require_plain_surface
    from refine_dense import inspect
    import json
    import time
    started=time.monotonic()
    key="stone_thrower"
    def tick(v):print(key,round(time.monotonic()-started,1),v,flush=True)
    src=output_folder(parent,key)
    dest=output_folder(version,key)
    if dest.exists():raise FileExistsError(dest)
    if steps<1 or not verified(src):raise ValueError("Invalid source or number of steps")
    require_plain_surface(src)
    unit=discover(ASSETS)[key]
    seq=PixelCentre(unit)
    report=json.loads((src/"report.json").read_bytes())
    angle=report["angle"]
    scale=seq.orbit.meters_per_pixel
    prev,_=previous(unit)
    if json.loads(json.dumps(seq.manifest()))!=report["registration"] or sha(prev/"walk.glb")!=report["previous_hash"]:
        raise ValueError("Source mismatch")
    raw=load_surface(src,scale)
    skin=Skin.load(src/"skin.npz")
    validate_parent(src,raw,skin,scale)
    source=rolling_profile(profiles(seq,angle))
    if source["turns"]!=[1.]*4 or seq.period!=30:raise ValueError("Unexpected wheel movement")
    body,rig=seats(raw,skin)
    body,history=repair(body,rig,tick,iterations=80,include_rest=True,substeps=16)
    joined,motion=assemble(body,rig,report["bind"],source["speed"][0])
    mesh,bones=fit(seq,angle,joined,motion,steps,tick)
    a,b=crossings(mesh,bones)
    if len(a) or len(b) or not mesh.is_volume:
        raise ValueError(f"Unresolved wheel contacts ({len(a)} in rest, {len(b)} in motion)")
    dest.mkdir(parents=True)
    save(dest/"parent.json",dict(version=parent,hash=report["hashes"]["walk.glb"]))
    save(dest/"contacts.json",history)
    np.savez(dest/"surface.npz",v=mesh.vertices,f=mesh.faces)
    bones.save(dest/"skin.npz")
    save(dest/"drums.json",dict(meters_per_pixel=scale,source=source,joints=bones.names[-4:],steps=steps))
    export(unit,seq,native(ROOT),angle,report["bind"],mesh,bones,prev,dest,tick,4,True,True)
    validate_parent(dest,mesh,bones,scale)
    save(dest/"disc_match.json",profile_report(seq,angle,src,dest))
    inspect(version+"/"+key,unit,16)


if __name__=="__main__":
    import argparse
    import os
    from night_worker import throttle
    parser=argparse.ArgumentParser()
    parser.add_argument("--version",required=True)
    parser.add_argument("--parent",required=True)
    parser.add_argument("--steps",type=int,default=270)
    args=parser.parse_args()
    device=os.environ.get("CUDA_VISIBLE_DEVICES")
    throttle(2)
    if device is None:os.environ.pop("CUDA_VISIBLE_DEVICES",None)
    else:os.environ["CUDA_VISIBLE_DEVICES"]=device
    torch.set_num_threads(1)
    trial(args.parent,args.version,args.steps)