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


def repaint(unit,parent,version,diffusion):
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
    validate_parent(src,m,skin,seq.orbit.meters_per_pixel)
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
    rays,raw=samples(seq,angle,base,rows=seq.period,cap=12_000_000)
    save(dest/"parent.json",dict(version=parent,hash=record["hashes"]["walk.glb"],base=sha(base),
                                 rays=len(rays),rows=seq.period,diffusion=diffusion))
    tex=refine(raw,rays,passes=18,diffusion=diffusion,anchor=.03)
    del rays
    torch.cuda.empty_cache()
    replace_atlas(base,dest/"walk.glb",tex)
    check_equal(original,playback(dest/"walk.glb"))
    del original
    assess(unit,seq,native(ROOT),angle,record["bind"],skin,prev,dest,tick,4,True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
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
        repaint(units[name],parent,args.version,args.diffusion)