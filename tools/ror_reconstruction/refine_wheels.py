"""Detect a rotating radial pattern on the two exposed side views of each wheel."""
import numpy as np
from scipy import ndimage as ndi

# Initial axle measurements in the common orthographic game coordinates.
AXLES={
    "chariot": (71.,77.,45.,47.,10.0,7.),
    "chariot_archer": (65.,77.,45.,46.,5.,8.),
    "scythed_chariot": (71.,77.,45.,47.,11.,8.),
}


def observations(seq):
    o=seq.orbit
    x,y,z,r,w,h=AXLES[seq.unit.name]
    n=seq.period
    angle=np.linspace(0,np.pi,360,endpoint=False)
    radii=np.arange(.38*r,.66*r)[:,None]
    signs=[1,-1]
    result=[]
    for side in signs:
        d=16 if side==1 else 0
        cx,cy=(o.basis(d,30)[:2]@np.array([side*x,y,z]))+o.anchor
        pts=np.stack([cy+np.sin(angle)*radii*np.cos(np.radians(30)),cx+np.cos(angle)*radii])
        rows=[]
        for p in range(n):
            mask=np.asarray(seq.frame(d,p).getchannel("A"))/255.
            rows.append(ndi.map_coordinates(mask,pts,order=1,mode="constant").mean(0))
        result.append(rows)
    return np.asarray(result)


def periodic(profiles):
    # The visible semicircle carries half the frequency of a full revolution.
    spectra=np.fft.rfft(profiles-profiles.mean(2,keepdims=True),axis=2)/profiles.shape[2]
    strength=np.abs(spectra).mean((0,1))
    freq=int(strength[2:9].argmax()+2)
    spokes=freq*2
    phases=np.unwrap(np.angle(spectra[:,:,freq]),axis=1)*np.array([1.,-1.])[:,None]/spokes
    index=np.arange(profiles.shape[1])
    slope=np.mean([np.polyfit(index,a,1)[0] for a in phases])
    # Snap to the closest number of complete turns only when measured motion agrees.
    rotations=slope*len(index)/(2*np.pi)
    step=np.round(rotations)*2*np.pi/len(index)
    base=np.angle(np.exp(1j*spokes*(phases-step*index)).mean())/spokes
    fit=base+step*index
    residual=np.angle(np.exp(1j*spokes*(phases-fit)))/spokes
    return dict(spokes=spokes,turns=float(rotations),strength=float(strength[freq]),
                step=float(np.degrees(step)),phase=float(np.degrees(base)),
                rms_deg=float(np.degrees(np.mean(residual**2)**.5)),
                coverage=profiles.mean(axis=(1,2)).tolist())


def wheel_mesh(name,metrics,bind):
    """Build a single closed wheel surface by sampling a union of implicit solids."""
    from skimage.measure import marching_cubes
    import trimesh
    from refine_shape import reduce_closed
    x,y,z,r,width,depth=AXLES[name]
    phi=np.radians(metrics["phase"]+bind*metrics["step"])
    count=metrics["spokes"]
    step=.55
    dz,dy,dx=np.mgrid[-94:95,-94:95,-27:28].astype(np.float32)*step
    rho=np.hypot(dy,dz)
    ring=np.maximum(np.abs(dx)-depth*.5,np.abs(rho-r+width*.5)-width*.5)
    hub=np.maximum(np.abs(dx)-9.8,rho-6.8)
    sector=2*np.pi/count
    a=(np.arctan2(dz,dy)-phi+sector/2)%sector-sector/2
    # The observed fraction of bright pixels in the exposed semicircle
    # determines the width. Clearance between spokes is retained at the hub.
    fraction=np.mean(metrics["coverage"])
    half_width=np.pi*23*fraction/count-.42
    if name=="scythed_chariot":
        half_width=1.25+3.1*np.maximum(0,1-((rho-21)/15)**2)
    spoke_width=1.25 if name=="chariot" else 1.65
    spoke=np.maximum.reduce([np.abs(rho*np.sin(a))-half_width,
                             np.abs(dx)-spoke_width,rho-(r-width*.55)])
    field=np.minimum.reduce([ring,hub,spoke])
    v,f,_,_=marching_cubes(field,.013,allow_degenerate=False)
    m=trimesh.Trimesh((v[:,::-1]-[27,94,94])*step,f,process=True)
    m.fix_normals(multibody=True)
    trimesh.smoothing.filter_taubin(m,lamb=.45,nu=.48,iterations=6)
    wheel=reduce_closed(m,5200)
    if wheel.euler_number!=2-2*count or wheel.body_count!=1:
        raise ValueError(f"Incorrect number of wheel openings: {wheel.euler_number}")
    return wheel


def remove_wheels(name,pts):
    x,y,z,r,w,h=AXLES[name]
    radial=np.hypot(pts[:,1]-y,pts[:,2]-z)
    offset=np.abs(np.abs(pts[:,0])-x)
    return (offset<np.where(radial<12,12,7))&(radial<r+3)


def assemble(mesh,skin,name,metrics,pose):
    from scipy.spatial.transform import Rotation
    import trimesh
    wheel=wheel_mesh(name,metrics,pose)
    x,y,z,*_=AXLES[name]
    count=len(skin.pos)
    rotation=Rotation.from_euler("x",(np.arange(count)-pose)*metrics["step"],degrees=True).as_matrix()
    parts=[mesh]
    for side in (-1,1):
        centre=np.array([side*x,y,z])
        parts.append(wheel.copy().apply_translation(centre))
        idx=len(skin.names)
        skin.names.append("Wheel.L" if side==1 else "Wheel.R")
        skin.parents.append(0)
        skin.joints=np.vstack([skin.joints,centre])
        skin.tips=np.vstack([skin.tips,centre+[10*side,0,0]])
        skin.ids=np.vstack([skin.ids,np.tile([idx,0,0,0],(len(wheel.vertices),1))])
        skin.weights=np.vstack([skin.weights,np.tile([1.,0,0,0],(len(wheel.vertices),1))])
        skin.world=np.concatenate([skin.world,rotation[:,None]],axis=1)
        skin.pos=np.concatenate([skin.pos,np.tile(centre,(count,1,1))],axis=1)
    return trimesh.util.concatenate(parts),skin


def verify_rotation(seq,folder):
    """Measure the decoded animation in the same profiles as the source."""
    from night_review import playback
    from refine_shape import native,ROOT
    from night_hull import render
    lib=native(ROOT)
    data=playback(folder/"walk.glb")
    class Replay:
        orbit=seq.orbit
        period=seq.period
        unit=seq.unit
        def frame(self,d,p):
            from PIL import Image
            xyz,faces,uv,rgb,_=data
            projected=(xyz[p]/self.orbit.meters_per_pixel)@self.orbit.basis(d,30).T
            projected[:,:2]+=self.orbit.anchor
            return Image.fromarray(render(lib,projected,faces,uv,rgb,self.orbit.canvas_size))
    return observations(Replay())


def trial(name,version,horse=False,steps=250,separate=False):
    from refine_shape import prepare,clean_surface,ROOT
    from refine_fit import fit
    from refine_tune import optimize
    from refine_export import export
    from night_worker import save
    import time
    import torch
    torch.set_num_threads(1)
    t=time.monotonic()
    def tick(msg):
        print(name,round(time.monotonic()-t,1),msg,flush=True)
    from refine_source import output_folder
    dest=output_folder(version,name)
    if (dest/"report.json").exists():raise FileExistsError(dest)
    dest.mkdir(parents=True,exist_ok=True)
    unit,seq,lib,clouds,bind,ang,step,prev=prepare(name,tick,True)
    if horse:bind=0
    obs=observations(seq)
    metrics=periodic(obs)
    tick(metrics)
    if abs(metrics["turns"]-1)>.05 or metrics["rms_deg"]>3:
        raise ValueError("Unexpected wheel motion")
    def redact(pts):
        return remove_wheels(name,pts)
    clearance=None
    if separate:
        if name!="scythed_chariot" or not horse:
            raise ValueError("Only supported for the measured double team")
        import trimesh
        from refine_team import carve_team,Clearance
        parts,targets=carve_team(lib,seq,clouds,bind,ang,tick)
        m=trimesh.util.concatenate(parts)
        clearance=Clearance(parts)
    else:
        m=clean_surface(lib,seq,bind,ang,step*.60,budget=25500,exclude=redact)
        targets=[p[~redact(p)] for p in clouds]
    skin=fit(unit,m,targets,bind,tick,horse)
    m,skin=assemble(m,skin,name,metrics,bind)
    if separate:
        from refine_team import attach_frame
        attach_frame(parts,skin)
    tick(("initial",len(m.faces)))
    m,skin,history=optimize(seq,m,skin,ang,tick,steps,clearance=clearance)
    np.savez(dest/"surface.npz",v=m.vertices,f=m.faces)
    skin.save(dest/"skin.npz")
    save(dest/"history.json",history)
    export(unit,seq,lib,ang,bind,m,skin,prev,dest,tick)
    if separate:
        from refine_team import validate_separation
        at=0
        for part in parts:
            n=len(part.vertices)
            part.vertices=m.vertices[at:at+n]
            at+=n
        gaps=validate_separation(dest,parts,seq.orbit.meters_per_pixel)
        tick(("Minimum gap",gaps["min_gap_px"]))
    new=verify_rotation(seq,dest)
    old=verify_rotation(seq,prev)
    result=dict(source=metrics,initial=periodic(old),refined=periodic(new),
                profile_mae_before=float(abs(obs-old).mean()),profile_mae_after=float(abs(obs-new).mean()))
    save(dest/"wheels.json",result)
    tick(result)


if __name__=="__main__":
    import argparse
    import os
    from night_worker import throttle
    device=os.environ.get("CUDA_VISIBLE_DEVICES")
    throttle(2)
    if device is None:
        os.environ.pop("CUDA_VISIBLE_DEVICES",None)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"]=device
    parser=argparse.ArgumentParser()
    parser.add_argument("names",nargs="+",choices=list(AXLES))
    parser.add_argument("--separate",action="store_true")
    parser.add_argument("--horse",action="store_true")
    parser.add_argument("--version",required=True)
    parser.add_argument("--steps",type=int,default=250)
    args=parser.parse_args()
    for name in args.names:
        trial(name,args.version,args.horse,args.steps,args.separate)