"""Retriangulate a contact on an already split, validated folded surface."""
import argparse
import json
import os
import shutil
import time

import numpy as np
import torch
from night_hull import native
from night_worker import save,sha,throttle

from refine_color import refine,replace_atlas,samples
from refine_correct import schedule
from refine_correct_glb import write_shapes
from refine_deform import replay_error
from refine_dense import inspect,result
from refine_export import assess
from refine_fit import Skin
from refine_guard_correct import guard
from refine_impact import refit,check,write_turns
from refine_polish import load_surface,validate_parent
from refine_shape import previous
from refine_source import ASSETS,ROOT,PixelCentre,discover,output_folder
from refine_suite import verified


def coverage(seq,angle,src,dest,parent,patch):
    """Recover the original small shell's protected samples from before the fold repair."""
    from refine_fold import replay
    from refine_contours import Kernels,gpu
    from refine_rolling import pieces
    from refine_resurface import shell_support,footprint
    raw=output_folder(parent["version"],seq.unit.name)
    if sha(raw/"walk.glb")!=patch["source"] or patch["source"]!=parent["hash"]:
        raise ValueError("Original fold source changed")
    m=load_surface(raw,seq.orbit.meters_per_pixel)
    skin=Skin.load(raw/"skin.npz")
    validate_parent(raw,m,skin,seq.orbit.meters_per_pixel)
    _,ids=pieces(m)
    xyz=replay(gpu(m.vertices),skin)
    support=shell_support(Kernels(),seq,angle,m,xyz[::16],ids)
    if (len(ids)!=patch["vertices"] or len(support["pins"])!=patch["protected"]
            or support["background"]!=patch["background"] or len(support["visible"])!=patch["visible"]):
        raise ValueError("Original shell coverage changed")
    support.update(vertices=ids,samples=len(xyz),contacts=patch["crossings"],
                   joint=patch["joint"],diameter_px=patch["diameter_px"])
    del xyz
    torch.cuda.empty_cache()
    result=footprint(native(ROOT),seq,angle,src/"walk.glb",dest/"walk.glb",support)
    if (result["lost"] or result["before"]["iou"]!=patch["after"]["iou"]
            or result["after"]["iou"]<patch["after"]["iou"]):
        raise ValueError("Original contact region degraded")
    return result


def run(unit,parent,version,edges):
    started=time.monotonic()
    name=unit.name
    def tick(item):print(name,round(time.monotonic()-started,2),item,flush=True)
    src=output_folder(parent,name)
    dest=output_folder(version,name)
    if dest.exists():raise FileExistsError(dest)
    if not verified(src):raise ValueError("Input export is incomplete")
    def read(key):return json.loads((src/(key+".json")).read_bytes())
    rec,geometry,meta=read("report"),read("geometry"),read("corrective")
    digest=sha(src/"walk.glb")
    dense=result(ROOT/"experiments",digest,geometry["crossing_pairs"],geometry["topology"]["rest_crossing_pairs"])
    seq=PixelCentre(unit)
    prev,_=previous(unit)
    angle=rec["angle"]
    scale=seq.orbit.meters_per_pixel
    patch=meta["surface_patch"]
    if ("fold" not in patch or patch["output"]!=digest or patch["lost"]
            or any(t in meta for t in ("attachment","stride","interval"))
            or angle!=30 or not dense or dense["substeps"]!=16 or dense["peak"] or dense["rest"]
            or len(meta["split"]["stages"])!=1
            or rec["registration"]!=json.loads(json.dumps(seq.manifest()))
            or rec["previous_hash"]!=sha(prev/"walk.glb")):
        raise ValueError("Expected a validated, single-level fold repair")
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
    mesh,skin,initial,out,interval,times=refit(shell,skin,sh,meta["options"]["maximum"],edges,tick)
    if interval["post_turn"] or not np.array_equal(initial,out):
        raise ValueError("Turn did not resolve every crossing")
    delta,points,bounds=guard(mesh,skin,out,tick,gradual=True)
    check(mesh,skin,delta,initial,interval,times,tick)
    interval.update(solve=parent,hash=digest)
    tick(interval)
    torch.cuda.empty_cache()
    dest.mkdir(parents=True)
    stage=dest/"retriangulated"
    stage.mkdir()
    write_turns(original/"walk.glb",stage/"walk.glb",scale,mesh,interval["turns"])
    validate_parent(stage,mesh,skin,scale)
    base=dest/"unpainted.glb"
    write_shapes(stage/"walk.glb",base,scale,mesh,delta,weights)
    tick("Fitting shared atlas")
    rays,raw=samples(seq,angle,base,rows=seq.period,cap=seq.period*32*seq.orbit.canvas_size**2)
    settings=dict(passes=90,diffusion=.045,anchor=.003,robust_floor=1.6)
    tex=refine(raw,rays,**settings)
    settings.update(all_visible=True,rays=len(rays))
    del rays
    torch.cuda.empty_cache()
    replace_atlas(base,dest/"walk.glb",tex)
    error=replay_error(dest/"walk.glb",mesh,scale,points)
    if not error<=.008:raise ValueError("Incorrect animation after export")
    interval["output"]=sha(dest/"walk.glb")
    interval["fold_region"]=coverage(seq,angle,src,dest,meta["parent"],patch)
    tick(("Original fold support",interval["fold_region"]))
    skin.save(dest/"skin.npz")
    np.savez(dest/"surface.npz",v=mesh.vertices,f=mesh.faces)
    np.savez(dest/"correction.npz",points=points,base=mesh.vertices,scale=scale,weights=weights,shape=delta)
    ref=dict(version=parent,hash=digest)
    save(dest/"parent.json",ref)
    shutil.copyfile(src/"history.json",dest/"history.json")
    save(dest/"corrective.json",dict(parent=ref,guard=bounds,interval=interval,
         replay_px=error,texture=settings,mean_px=float(np.linalg.norm(delta,axis=-1).mean()),
         **{k:meta[k] for k in ("split","options","knots","samples","selected_step")}))
    assess(unit,seq,native(ROOT),angle,rec["bind"],skin,prev,dest,tick,4,True)
    inspect(version+"/"+name,unit,16)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("case")
    parser.add_argument("--version",required=True)
    parser.add_argument("--edge",dest="edges",type=int,nargs=2,action="append",required=True)
    args=parser.parse_args()
    version,name=args.case.split("/")
    device=os.environ.get("CUDA_VISIBLE_DEVICES")
    throttle(2)
    if device is None:os.environ.pop("CUDA_VISIBLE_DEVICES",None)
    else:os.environ["CUDA_VISIBLE_DEVICES"]=device
    torch.set_num_threads(1)
    run(discover(ASSETS)[name],version,args.version,args.edges)