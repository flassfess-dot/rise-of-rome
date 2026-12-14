"""Bake the single lion surface and cache fields for joint fitting, in source pixels."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import trimesh
import torch

from lion_align import source
from orbit import Orbit
from reconstruct_cycle import sha256, write_json
from shape import carve
from texture import bake, verify_glb
from lion_skin import BIND

STEP=1.45


def prepare(cycle, cache):
    cache.mkdir(parents=True,exist_ok=True)
    spec=json.loads((cycle/"cycle-input.json").read_bytes())
    info=json.loads((cycle/"aligned/cycle.json").read_bytes())
    orbit=Orbit(**spec["preset"])
    assert info["raw_manifest_sha256"]==sha256(cycle/"cycle-input.json")
    for i,rec in enumerate(info["surfaces"]):
        if sha256(cycle/f"aligned/{i:02}.npz")!=rec["sha256"]:
            raise ValueError(f"Stale pose {i}")
    v=np.load(cycle/f"aligned/{BIND:02}.npz")
    mesh=trimesh.Trimesh(v["v"],v["f"],process=False)
    assert mesh.is_volume and mesh.euler_number==2 and mesh.body_count==1
    # Regularise the quantised outline without shrinking the toes or tail.
    trimesh.smoothing.filter_taubin(mesh,lamb=.52,nu=.51,iterations=10)
    bake(orbit,info["elevation"],source(cycle,BIND,0,True).parent,mesh.vertices,mesh.faces,1536,cache)
    verify_glb((cache/"model.glb").read_bytes(),len(mesh.faces),1536)
    print("Baked",flush=True)
    fields=None
    for i in range(info["frames"]):
        masks=[np.array(Image.open(source(cycle,i,d)).getchannel("A"))>127 for d in range(32)]
        dist=np.float32([ndi.distance_transform_edt(m)-ndi.distance_transform_edt(~m) for m in masks])
        field=carve(orbit,torch.from_numpy(dist).cuda(),info["elevation"],STEP,range(32),True)
        if fields is None:
            fields=np.lib.format.open_memmap(cache/"sdf.npy","w+",np.float16,shape=(info["frames"],*field.shape))
        fields[i]=ndi.gaussian_filter(field,.40)
        if i%5==0:
            print("Field",i,field.shape,flush=True)
    fields.flush()
    write_json(cache/"bake.json",dict(bind=BIND,step=STEP,cycle=sha256(cycle/"aligned/cycle.json"),
                                     model=sha256(cache/"model.glb"),size=1536))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cycle",type=Path)
    cli.add_argument("cache",type=Path)
    args=cli.parse_args()
    prepare(args.cycle,args.cache)
