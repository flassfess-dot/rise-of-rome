"""Continue from a verified fixed rig, preserving the original comparison data."""
import argparse
import json
import os
import time
import numpy as np
import torch
import trimesh

from refine_shape import prepare
from refine_fit import Skin
from refine_export import export
from refine_source import output_folder
from refine_tune import optimize
from night_worker import save,throttle,sha


def load_surface(src,scale):
    if (src/"surface.npz").is_file():
        with np.load(src/"surface.npz") as mesh:
            return trimesh.Trimesh(mesh["v"],mesh["f"],process=False)
    from rig_gltf import read_mesh
    from scipy.spatial import cKDTree
    v=np.load(src/"rest.npy")
    split,_,f,*_=read_mesh(src/"walk.glb")
    distance,weld=cKDTree(v).query(split/scale)
    if distance.max()>.001 or len(np.unique(weld))!=len(v):
        raise ValueError("Rest mesh cannot be recovered from this export")
    mesh=trimesh.Trimesh(v,weld[f],process=False)
    if not mesh.is_volume:raise ValueError("Invalid welded surface")
    return mesh


def validate_parent(src,mesh,skin,scale):
    from night_review import playback
    from rig_gltf import read_mesh
    from scipy.spatial import cKDTree
    if not mesh.is_volume:raise ValueError("Invalid parent topology")
    split=read_mesh(src/"walk.glb")[0]
    distance,indices=cKDTree(mesh.vertices).query(split/scale)
    xyz,faces,*_=playback(src/"walk.glb")
    if distance.max()>.001 or len(np.unique(indices))!=len(mesh.vertices):
        raise ValueError("Rest vertices differ from GLB")
    def ordered(f):
        f=np.sort(f,axis=1)
        return f[np.lexsort(f.T)]
    if not np.array_equal(ordered(indices[faces]),ordered(mesh.faces)):
        raise ValueError("Source topology differs from GLB")
    original=skin.points(mesh.vertices)
    if len(original)!=len(xyz) or not np.allclose(original[:,indices],xyz/scale,rtol=0.,atol=.002):
        raise ValueError("Source animation differs from GLB")


def trial(name,version,parent,steps,review,precise=False,split=0,protect=False):
    if steps<0 or (precise and steps==0):raise ValueError("Invalid pass length")
    start=time.monotonic()
    def tick(v):
        print(name,round(time.monotonic()-start,1),v,flush=True)
    src=output_folder(parent,name)
    dest=output_folder(version,name)
    if src==dest or (dest/"report.json").is_file():raise FileExistsError(dest)
    dest.mkdir(exist_ok=True,parents=True)
    unit,seq,lib,clouds,_,ang,step,prev=prepare(name,tick,True)
    rec=json.loads((src/"report.json").read_bytes())
    if (json.loads(json.dumps(seq.manifest()))!=rec["registration"] or rec["angle"]!=ang
            or sha(src/"walk.glb")!=rec["hashes"]["walk.glb"]):
        raise ValueError("The reference changed")
    bind=rec["bind"]
    m=load_surface(src,seq.orbit.meters_per_pixel)
    skin=Skin.load(src/"skin.npz")
    validate_parent(src,m,skin,seq.orbit.meters_per_pixel)
    if split:
        from refine_split import refine
        if split<1:raise ValueError("Positive subdivision budget required")
        m,skin=refine(m,skin,split,tick)
    if protect:
        from dataclasses import replace
        if rec["max_pairs"] or any(not name.startswith("Surface.") for name in skin.names[1:]):
            raise ValueError("Protect requires a clean parent with independent surface controls")
        reference=m.copy()
        baseline=replace(skin,weights=skin.weights.copy(),world=skin.world.copy(),pos=skin.pos.copy())
    history=[]
    if steps:
        m,skin,history=optimize(seq,m,skin,ang,tick,steps,polish=True,precise=precise,subdivided=bool(split))
        torch.cuda.empty_cache()
    from refine_subframe import repair
    m,contacts=repair(m,skin,tick)
    if protect:
        from refine_rollback import recover
        torch.cuda.empty_cache()
        m,skin=recover(m,skin,reference,baseline,tick)
    save(dest/"contacts.json",contacts)
    np.savez(dest/"surface.npz",v=m.vertices,f=m.faces)
    skin.save(dest/"skin.npz")
    save(dest/"history.json",history)
    save(dest/"parent.json",dict(version=parent,hash=rec["hashes"]["walk.glb"],steps=steps,precise=precise,split=split,protect=protect))
    if review:
        torch.cuda.empty_cache()
        export(unit,seq,lib,ang,bind,m,skin,prev,dest,tick)


if __name__=="__main__":
    device=os.environ.get("CUDA_VISIBLE_DEVICES")
    throttle(2)
    if device is None:os.environ.pop("CUDA_VISIBLE_DEVICES",None)
    else:os.environ["CUDA_VISIBLE_DEVICES"]=device
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument("names",nargs="+")
    parser.add_argument("--version",required=True)
    parser.add_argument("--parent",required=True)
    parser.add_argument("--steps",type=int,default=150)
    parser.add_argument("--split",type=int,default=0,help="Maximum number of edge midpoints")
    parser.add_argument("--protect",action="store_true",help="Restore clean motion locally before export")
    parser.add_argument("--precise",action="store_true")
    parser.add_argument("--export",action="store_true")
    args=parser.parse_args()
    for name in args.names:
        trial(name,args.version,args.parent,args.steps,args.export,args.precise,args.split,args.protect)