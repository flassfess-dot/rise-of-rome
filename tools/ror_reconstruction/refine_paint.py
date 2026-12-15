"""Re-estimate a single shared texture on the frozen animation and UV layout."""
import argparse
import json
import os
import shutil
import time
import numpy as np
import torch

from night_hull import native
from night_review import playback
from night_worker import save,sha,throttle
from refine_color import refine,replace_atlas,samples
from refine_export import assess
from refine_fit import Skin
from refine_shape import previous
from refine_polish import load_surface,validate_parent
from refine_source import ASSETS,ROOT,PixelCentre,discover,output_folder
from refine_suite import verified


def check_equal(a,b):
    if any(not np.array_equal(x,y) for x,y in zip(a[:3],b[:3])):
        raise ValueError("Geometry, UVs or motion changed")


def check_corrective(src,record,mesh,scale):
    """Continue only from a fully checked plain corrective export."""
    from refine_deform import replay_error
    from refine_dense import result
    meta=json.loads((src/"corrective.json").read_bytes())
    if (any(k in meta for k in ("attachment","stride","surface_patch"))
            or any((src/k).exists() for k in ("feature.json","basket.json","axle.json","oars.json","drums.json"))):
        raise ValueError("This pass requires a plain corrected surface")
    report=json.loads((src/"geometry.json").read_bytes())
    reference=report["crossing_pairs"]
    digest=record["hashes"]["walk.glb"]
    audit=result(ROOT/"experiments",digest,reference,report["topology"]["rest_crossing_pairs"])
    if not audit or audit["substeps"]!=16 or audit["peak"] or audit["rest"] or "corrective" not in audit:
        raise ValueError("Unverified correction")
    with np.load(src/"correction.npz") as data:
        if not np.array_equal(data["base"],mesh.vertices):raise ValueError("Different base shape")
        error=replay_error(src/"walk.glb",mesh,scale,data["points"])
        if not error<=.008:raise ValueError("Cannot reproduce animation")
    return meta


def repaint(unit,parent,version,diffusion,corrective=False,all_visible=False):
    name=unit.name
    start=time.monotonic()
    def tick(v):print(name,round(time.monotonic()-start,1),v,flush=True)
    src=output_folder(parent,name)
    dest=output_folder(version,name)
    if src==dest or dest.exists():raise FileExistsError(dest)
    if not verified(src):raise ValueError("Input export is incomplete")
    record=json.loads((src/"report.json").read_bytes())
    seq=PixelCentre(unit)
    angle=record["angle"]
    prev,_=previous(unit)
    if json.loads(json.dumps(seq.manifest()))!=record["registration"] or sha(prev/"walk.glb")!=record["previous_hash"]:
        raise ValueError("References changed")
    m=load_surface(src,seq.orbit.meters_per_pixel)
    skin=Skin.load(src/"skin.npz")
    if corrective:meta=check_corrective(src,record,m,seq.orbit.meters_per_pixel)
    else:validate_parent(src,m,skin,seq.orbit.meters_per_pixel)
    original=playback(src/"walk.glb")
    base=src/"unpainted.glb" if (src/"unpainted.glb").exists() else src/"walk.glb"
    check_equal(original,playback(base))
    dest.mkdir(parents=True)
    for filename in ["axle.json","basket.json","feature.json","detail.json","wheels.json","separation.json","thin-region.json",
                     "line-fit.npy","guide.json","profile.json","islands.json"]:
        if (src/filename).is_file():shutil.copyfile(src/filename,dest/filename)
    skin.save(dest/"skin.npz")
    np.savez(dest/"surface.npz",v=m.vertices,f=m.faces)
    shutil.copyfile(base,dest/"unpainted.glb")
    tick("Fitting all phases")
    cap=seq.orbit.canvas_size**2*32*seq.period if all_visible else 12_000_000
    rays,raw=samples(seq,angle,base,rows=seq.period,cap=cap)
    save(dest/"parent.json",dict(version=parent,hash=record["hashes"]["walk.glb"],base=sha(base),
                                 rays=len(rays),rows=seq.period,diffusion=diffusion))
    if corrective:
        settings=dict(passes=90,diffusion=diffusion,anchor=.003,robust_floor=1.6)
        if all_visible:settings.update(passes=52,anchor=.015,robust_floor=3.2)
        tex=refine(raw,rays,**settings)
        if all_visible:settings.update(all_visible=True,rays=len(rays))
    else:
        tex=refine(raw,rays,passes=18,diffusion=diffusion,anchor=.03)
    del rays
    torch.cuda.empty_cache()
    replace_atlas(base,dest/"walk.glb",tex)
    check_equal(original,playback(dest/"walk.glb"))
    if corrective:
        shutil.copyfile(src/"correction.npz",dest/"correction.npz")
        if sha(dest/"correction.npz")!=record["hashes"]["correction.npz"]:raise ValueError("Correction changed")
        meta.update(texture=settings,prior_texture=record["hashes"]["walk.glb"])
        if "interval" in meta:
            if meta["interval"]["output"]!=record["hashes"]["walk.glb"]:raise ValueError("Surface changed")
            meta["interval"]["output"]=sha(dest/"walk.glb")
        save(dest/"corrective.json",meta)
    del original
    assess(unit,seq,native(ROOT),angle,record["bind"],skin,prev,dest,tick,4,True)
    if corrective:
        from refine_dense import inspect
        inspect(version+"/"+name,unit,16)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--all-visible",action="store_true",help="Include every valid projection on large multi-view atlases")
    parser.add_argument("--corrective",action="store_true",help="Refit a shared texture without changing the existing shape keys")
    parser.add_argument("--version",required=True)
    parser.add_argument("--diffusion",type=float,default=.65)
    parser.add_argument("cases",nargs="+",help="version/unit")
    args=parser.parse_args()
    if not 0.<=args.diffusion<=1.:parser.error("Use a diffusion weight in [0,1]")
    device=os.environ.get("CUDA_VISIBLE_DEVICES")
    throttle(2)
    if device is None:os.environ.pop("CUDA_VISIBLE_DEVICES",None)
    else:os.environ["CUDA_VISIBLE_DEVICES"]=device
    torch.set_num_threads(1)
    units=discover(ASSETS)
    for case in args.cases:
        parent,name=case.split("/")
        repaint(units[name],parent,args.version,args.diffusion,args.corrective,args.all_visible)