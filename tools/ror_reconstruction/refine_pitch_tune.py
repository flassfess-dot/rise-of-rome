"""Calibrate small residual changes of the common axle trajectory or wall height."""
import argparse
import copy
import time
import numpy as np
import torch

from night_worker import save,sha
from refine_cart_views import light
from refine_contours import Silhouettes,gpu
from refine_fit import Skin
from refine_impact import sweep
from refine_pitch_fit import confirm,evaluate,metric,transition
from refine_polish import load_surface
from refine_silhouette_fit import read
from refine_source import ASSETS,PixelCentre,discover,output_folder
from refine_subframe import affine


def tune(angle):
    """Adjust two changes of direction with smooth, bounded angular offsets in radians."""
    if angle.shape!=(45,):raise ValueError("Check phase count")
    def bump(x,width):
        return np.exp(-.5*((np.arange(45)-x)/width)**2)
    return (angle-.002*bump(17.6,1.18)-.00046*bump(25.,1.4)
            -.00024*bump(14.1,.75)- .000325556*bump(16.,.63))


def side_profile(vertices,change):
    """Carry one symmetric correction up from the base to the lip of the high box."""
    from refine_pitch_wall import wall
    if len(vertices)!=71*26 or np.any(change!=change[:1]):raise ValueError("Check high wall")
    h,side=wall(vertices)
    distance=np.abs(np.arange(71)-35)/35.
    ramp=np.repeat(.5+.5*np.tanh((distance-.835871)*6.),26)
    scale=(.639131*(1.-ramp)+.343232*ramp).astype("f")
    tip=side*h.sum(1)[:,None]*[.048656,.010741,-.021494]
    return change*scale[None,:,None]+tip.astype(change.dtype)


def run(unit,trial,output):
    start=time.monotonic()
    name=unit.name
    seq=PixelCentre(unit)
    src=output_folder(trial,name)
    proof=read(src/"fit.json")
    dest=output_folder(output,name)
    if dest.exists():raise FileExistsError(dest)
    origin=output_folder(proof["origin"],name)
    if (proof["source"]!=sha(origin/"assembly.glb") or not proof.get("tuning")
            or any(sha(src/f)!=v for f,v in proof["files"].items())):
        raise ValueError("Changed prior")
    rig=output_folder(proof["rig"],name)
    mesh=load_surface(rig,seq.orbit.meters_per_pixel)
    prev=Skin.load(src/"skin.npz")
    old=Skin.load(rig/"skin.npz")
    model=Silhouettes(seq,30,mesh)
    with np.load(origin/"correction.npz") as p:ref=dict(p)
    with np.load(origin/"standing.npz") as data:tag=data["roles"]
    with np.load(src/"correction.npz") as p:pack=dict(p)
    with np.load(src/"pitch.npz") as p:angle,pivot=p["angle"],p["pivot"]
    j=proof["joint"]
    new=copy.deepcopy(old)
    if name=="chariot_archer":
        if proof["parameters"][1:]!=[70.,110.]:raise ValueError("Check fit")
        prior=transition(mesh,old,copy.deepcopy(old),tag,ref,angle,70.,110.)[0]
        theta=tune(angle)
        motion,_,_,_,change=transition(mesh,old,new,tag,ref,theta,70.,110.)
        q=pack["shape"]+(motion-prior)
        change["body"]=proof["change"]["body"]
    else:
        if np.any(angle) or name!="chariot":raise ValueError("Expected ordinary chariot")
        q=pack["shape"].copy()
        q[:,tag=="Body"]=side_profile(mesh.vertices[tag=="Body"],q[:,tag=="Body"])
        change=dict(body=float(np.linalg.norm(q[:,tag=="Body"],axis=2).max()))
        theta=angle.copy()
    pts=evaluate(affine(new,1).contiguous(),gpu(mesh.vertices),gpu(pack["weights"]),gpu(q))
    scores=model.forces(pts,per_view=True)[1].cpu().numpy()
    base=np.array(read(origin/"scores.json")["values"])[:,:,1,0].T
    diff=scores-base
    print(name,"score",scores.mean(),scores.min(),diff.min(),np.argwhere(diff<0.)[:8],flush=True)
    data=pts.cpu().numpy()
    d=data-pack["points"]
    change.update(peak=float(np.linalg.norm(d,axis=2).max()),
                  acceleration=float(np.linalg.norm(np.roll(d,1,0)+np.roll(d,-1,0)-2*d,axis=2).max()),
                  degrees=float(np.degrees(abs(theta-angle).max())))
    k=model.k
    del model
    torch.cuda.empty_cache()
    checks=metric(mesh,prev,new,pack["shape"],q)
    print(name,"calibration",change,checks,flush=True)
    if (not np.isfinite(list(change.values())+list(checks.values())).all() or
            checks["area_min"]<.60 or checks["edge_min"]<.77 or checks["edge_max"]>1.3 or
            change["acceleration"]>.60 or change["degrees"]>.16):
        raise ValueError("Unsafe motion or surface")
    torch.cuda.empty_cache()
    hits=sweep(k,mesh,new,q,128)
    actual,times,local=confirm(mesh,new,q,hits,j)
    print(name,"sweep",len(hits),len(times),local,actual[:8],flush=True)
    if len(actual):raise ValueError("Contact on calibrated vehicle")
    dest.mkdir(parents=True,exist_ok=False)
    np.savez(dest/"correction.npz",base=mesh.vertices,shape=q,weights=pack["weights"],points=data,scale=pack["scale"])
    new.save(dest/"skin.npz")
    np.savez(dest/"pitch.npz",angle=theta,pivot=pivot,hits=hits)
    proof.update(previous=sha(src/"fit.json"),previous_label=trial,correction_checks=checks,
                 change=change,verify=times,local=local,side_profile=name=="chariot",
                 degrees=np.degrees([theta.min(),theta.max()]).tolist(),seconds=time.monotonic()-start,
                 files={p.name:sha(p) for p in dest.iterdir()})
    save(dest/"fit.json",proof)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("fit")
    parser.add_argument("output")
    parser.add_argument("name")
    args=parser.parse_args()
    light()
    run(discover(ASSETS)[args.name],args.fit,args.output)