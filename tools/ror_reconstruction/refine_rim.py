"""Calibrate the fixed rim shape in axle space without translating the hub."""
import argparse
import json
import os
import shutil
import time

import numpy as np
import torch

from night_hull import native
from night_worker import save,sha,throttle
from refine_attachment import trajectory
from refine_carriage import profile
from refine_color import refine,replace_atlas,samples
from refine_correct import schedule
from refine_correct_glb import write_shapes
from refine_crease import write_rest
from refine_deform import replay_error
from refine_dense import inspect,result
from refine_export import assess
from refine_fit import Skin
from refine_guard_correct import guard
from refine_impact import sweep,Kernels
from refine_polish import load_surface,validate_parent
from refine_rolling import controls,rims
from refine_shape import previous
from refine_source import ASSETS,ROOT,PixelCentre,discover,output_folder
from refine_spokes import check_surface
from refine_suite import verified


def offset(points,center,shift,fade):
    """Keep radius seven fixed. Apply one translation to the entire outer ring."""
    delta=np.asarray(shift,float)
    if delta.shape!=(2,) or not 0<np.linalg.norm(delta)<=1. or not 10<=fade<=24:
        raise ValueError("Invalid shared offset")
    radius=np.linalg.norm(points[:,1:]-center[1:],axis=1)
    alpha=np.clip((radius-7.)/fade,0.,1.)
    out=points.copy()
    out[:,1:]+=(alpha*alpha*(3.-2.*alpha))[:,None]*delta
    return out


def adjust(mesh,skin,shift,fade):
    groups=rims(mesh,skin)
    after=mesh.copy()
    fixed=[]
    for group,joint in zip(groups,controls(skin)):
        if not np.array_equal(np.sort(group),np.flatnonzero(skin.ids[:,0]==joint)):
            raise ValueError("Rim has multiple parts")
        points=mesh.vertices[group]
        center=skin.joints[joint]
        if np.ptp(skin.pos[:,joint],axis=0).max()>1.e-6:
            raise ValueError("Expected fixed axles")
        positions=offset(points,center,shift,fade)
        keep=np.linalg.norm(points[:,1:]-center[1:],axis=1)<=7.
        if not keep.any() or not np.array_equal(points[keep],positions[keep]):
            raise ValueError("Hub was displaced")
        after.vertices[group]=positions
        fixed.append(int(keep.sum()))
    info=check_surface(mesh,after)
    info.update(fixed=fixed,shift=list(shift),fade=fade)
    return after,groups,info


def run(unit,parent,version,shift,fade):
    started=time.monotonic()
    name=unit.name
    def tick(item):print(name,round(time.monotonic()-started,2),item,flush=True)
    src=output_folder(parent,name)
    dest=output_folder(version,name)
    if dest.exists():raise FileExistsError(dest)
    if not verified(src):raise ValueError("Input export is incomplete")
    def read(key):return json.loads((src/(key+".json")).read_bytes())
    rec,geometry,meta=read("report"),read("geometry"),read("corrective")
    axle=read("axle")
    item=meta["attachment"]
    digest=sha(src/"walk.glb")
    dense=result(ROOT/"experiments",digest,geometry["crossing_pairs"],geometry["topology"]["rest_crossing_pairs"])
    seq=PixelCentre(unit)
    prev,_=previous(unit)
    angle=rec["angle"]
    scale=seq.orbit.meters_per_pixel
    if (item["kind"]!="axle" or item["output"]!=digest or axle["horse_vertices"]
            or axle["meters_per_pixel"]!=scale or angle!=30 or not dense or dense["substeps"]!=16
            or dense["peak"] or dense["rest"] or len(meta["split"]["stages"])!=1
            or rec["registration"]!=json.loads(json.dumps(seq.manifest()))
            or rec["previous_hash"]!=sha(prev/"walk.glb")):
        raise ValueError("Expected a checked single horse carriage with split geometry")
    shell=load_surface(src,scale)
    skin=Skin.load(src/"skin.npz")
    original=src/"refined_0"
    validate_parent(original,shell,skin,scale)
    with np.load(src/"correction.npz") as pack:
        sh=pack["shape"]
        weights=pack["weights"]
        old=pack["points"]
        if (not np.array_equal(shell.vertices,pack["base"]) or float(pack["scale"])!=scale
                or not np.array_equal(weights,schedule(seq.period,len(sh)))
                or replay_error(src/"walk.glb",shell,scale,old)>.008):
            raise ValueError("Parent animation mismatch")
    mesh,groups,info=adjust(shell,skin,shift,fade)
    locked=np.concatenate(groups)
    if np.any(sh[:,locked]) or list(map(len,groups))!=item["counts"]:
        raise ValueError("Changed rigid controls")
    tick(info)
    delta,points,bounds=guard(mesh,skin,sh,tick,gradual=True,locked=locked)
    if not np.array_equal(delta,sh):
        raise ValueError("Shape controls changed")
    body=np.setdiff1d(np.arange(len(mesh.vertices)),locked)
    body_error=float(np.linalg.norm(points[:,body]-old[:,body],axis=2).max())
    if not body_error<=.0001:raise ValueError("Body moved")
    info.update(body_error_px=body_error,body_vertices=len(body))
    contacts=sweep(Kernels(),mesh,skin,sh,128)
    tick(("contact pairs",len(contacts)))
    if len(contacts):raise ValueError("Contact between poses")
    torch.cuda.empty_cache()
    dest.mkdir(parents=True)
    stage=dest/"refined_0"
    stage.mkdir()
    write_rest(original/"walk.glb",stage/"walk.glb",scale,shell,mesh)
    validate_parent(stage,mesh,skin,scale)
    base=dest/"unpainted.glb"
    write_shapes(stage/"walk.glb",base,scale,mesh,sh,weights)
    tick("Fitting shared atlas to all original projections")
    rays,raw=samples(seq,angle,base,rows=seq.period,cap=seq.period*32*seq.orbit.canvas_size**2)
    settings=dict(passes=52,diffusion=.08,anchor=.015,robust_floor=3.2)
    tex=refine(raw,rays,**settings)
    settings.update(all_visible=True,rays=len(rays))
    del rays
    torch.cuda.empty_cache()
    replace_atlas(base,dest/"walk.glb",tex)
    error=replay_error(dest/"walk.glb",mesh,scale,points)
    if not error<=.008:raise ValueError("Incorrect animation after export")
    errors=[trajectory(p,v[:,locked],surface.vertices[locked],scale)
            for p,v,surface in [(src,old,shell),(dest,points,mesh)]]
    if not max(errors)<=.008:raise ValueError("Wheel trajectory mismatch")
    metrics=profile(seq,prev,dest)
    prior=read("wheels")
    info.update(prior=prior["profile_mae_after"],mae=metrics["profile_mae_after"],
                prior_coverage=prior["refined"]["coverage"],coverage=metrics["refined"]["coverage"])
    tick(("profiles",info))
    if prior["source"]!=metrics["source"] or info["prior"]<=info["mae"]:
        raise ValueError("No gain in original spoke profiles")
    skin.save(dest/"skin.npz")
    np.savez(dest/"surface.npz",v=mesh.vertices,f=mesh.faces)
    np.savez(dest/"correction.npz",points=points,base=mesh.vertices,scale=scale,weights=weights,shape=sh)
    save(dest/"axle.json",axle)
    ref=dict(version=parent,hash=digest)
    save(dest/"parent.json",ref)
    shutil.copyfile(src/"history.json",dest/"history.json")
    item=dict(kind="axle",joints=item["joints"],counts=item["counts"],rigid=len(locked),
              locked=len(locked),frames=seq.period,errors_px=errors,maximum_px=0.,
              source=digest,output=sha(dest/"walk.glb"),rim=info)
    meta.update(parent=ref,guard=bounds,attachment=item,replay_px=error,texture=settings)
    save(dest/"corrective.json",meta)
    assess(unit,seq,native(ROOT),angle,rec["bind"],skin,prev,dest,tick,4,True)
    inspect(version+"/"+name,unit,16)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("case")
    parser.add_argument("--version",required=True)
    parser.add_argument("--offset",type=float,nargs=2,required=True,metavar=("Y","Z"))
    parser.add_argument("--fade",type=float,default=12.)
    args=parser.parse_args()
    version,name=args.case.split("/")
    device=os.environ.get("CUDA_VISIBLE_DEVICES")
    throttle(2)
    if device is None:os.environ.pop("CUDA_VISIBLE_DEVICES",None)
    else:os.environ["CUDA_VISIBLE_DEVICES"]=device
    torch.set_num_threads(1)
    run(discover(ASSETS)[name],version,args.version,args.offset,args.fade)