"""Local contact correction on an existing rig, preserving UVs and the full atlas."""
import argparse
import json
import os
import time

import numpy as np
import torch

from night_worker import save,sha,throttle
from night_hull import native
from refine_export import assess
from refine_fit import Skin
from refine_grip import reuse_atlas
from refine_hinges import resolve
from refine_polish import load_surface,validate_parent
from refine_shape import previous
from refine_source import ASSETS,ROOT,PixelCentre,discover,output_folder
from refine_suite import verified
from rig_gltf import read_mesh


def run(unit,parent,version):
    name=unit.name
    start=time.monotonic()
    def tick(v):print(name,round(time.monotonic()-start,1),v,flush=True)
    src=output_folder(parent,name)
    dest=output_folder(version,name)
    if dest.exists():raise FileExistsError(dest)
    if not verified(src):raise ValueError("Incomplete source")
    if any((src/p).is_file() for p in ("basket.json","feature.json","axle.json","wheels.json")):
        raise ValueError("Use component-specific solver")
    record=json.loads((src/"report.json").read_bytes())
    seq=PixelCentre(unit)
    prev,_=previous(unit)
    if json.loads(json.dumps(seq.manifest()))!=record["registration"] or sha(prev/"walk.glb")!=record["previous_hash"]:
        raise ValueError("References changed")
    scale=seq.orbit.meters_per_pixel
    mesh=load_surface(src,scale)
    skin=Skin.load(src/"skin.npz")
    validate_parent(src,mesh,skin,scale)
    out,rig,details=resolve(mesh,skin,tick)
    if out is mesh:
        tick("No improvement")
        return
    dest.mkdir(parents=True)
    reuse_atlas(src/"walk.glb",dest/"model.glb",mesh,out,scale)
    rig.export(out.vertices,dest,unit,scale)
    validate_parent(dest,out,rig,scale)
    a,b=read_mesh(src/"walk.glb"),read_mesh(dest/"walk.glb")
    if any(not np.array_equal(x,y) for x,y in zip(a[2:],b[2:])):
        raise ValueError("Topology, UV or texture changed")
    save(dest/"parent.json",dict(version=parent,hash=record["hashes"]["walk.glb"]))
    save(dest/"hinges.json",details)
    np.savez(dest/"surface.npz",v=out.vertices,f=out.faces)
    rig.save(dest/"skin.npz")
    assess(unit,seq,native(ROOT),record["angle"],record["bind"],rig,prev,dest,tick,4,
           record["shared_texture_fit"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--version",required=True)
    parser.add_argument("cases",nargs="+",help="version/unit")
    args=parser.parse_args()
    device=os.environ.get("CUDA_VISIBLE_DEVICES")
    throttle(2)
    if device is None:os.environ.pop("CUDA_VISIBLE_DEVICES",None)
    else:os.environ["CUDA_VISIBLE_DEVICES"]=device
    torch.set_num_threads(1)
    units=discover(ASSETS)
    for case in args.cases:
        parent,name=case.split("/")
        run(units[name],parent,args.version)