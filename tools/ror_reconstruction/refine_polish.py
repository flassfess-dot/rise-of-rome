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
    if (src/"correction.npz").is_file():raise ValueError("This solver requires the original rig in parent.json")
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


def trial(name,version,parent,steps,review,precise=False,split=0,protect=False,settle=False,folds=False,islands=False,guide=False,profile=False,balance=0.,debris=False,controls=0,mend=False,lower=None,waist=(66.,60.),ease=False,rest=False,substeps=4,all_phases=False):
    if settle:precise=True
    if steps<0 or (precise and steps==0):raise ValueError("Invalid pass length")
    start=time.monotonic()
    def tick(v):
        print(name,round(time.monotonic()-start,1),v,flush=True)
    src=output_folder(parent,name)
    dest=output_folder(version,name)
    if (src/"wheels.json").is_file():raise ValueError("Use refine_carriage.py for rolling assemblies")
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
    if lower:
        from refine_splice import transfer
        m,skin,details=transfer((m,skin),lower,rec,seq,waist)
        save(dest/"transfer.json",details)
        tick(("joined",details))
    basket=None
    if (src/"basket.json").is_file():
        if steps or split:raise ValueError("Use the dedicated basket solver for silhouette fitting")
        basket=json.loads((src/"basket.json").read_bytes())
        save(dest/"basket.json",basket)
    line=None
    guard=None
    if "Detail.01" in skin.names:
        from refine_thin import continuation
        if islands or split:raise ValueError("Keep the thin component and its adjacent surface intact")
        if profile and "Detail.Support" in skin.names:
            from refine_guide import prune_residue
            m,skin,fragments=prune_residue(seq,ang,m,skin)
            save(dest/"islands.json",fragments)
            tick(("residue",sum(row["removed"] for row in fragments),len(fragments)))
        line,guard=continuation(src,dest,m,skin,seq,steps>0)
    if guide:
        if line is None:raise ValueError("No line to follow")
        from refine_guide import continuation_guide
        skin,record=continuation_guide(m,skin,name)
        save(dest/"guide.json",record)
    if profile:
        if line is None:raise ValueError("No line to profile")
        from refine_profile import apply_profile
        m,record=apply_profile(m,skin,line,seq)
        save(dest/"profile.json",record)
        tick(("profile",record["initial_hits"],record["hits"],record["initial_iou"],record["iou"]))
    if islands:
        from refine_islands import prune
        if steps or split or basket:raise ValueError("Isolate component removal in its own pass")
        m,skin,detail=prune(seq,ang,m,skin)
        save(dest/"islands.json",detail)
        tick(("shells",detail))
    if debris:
        from refine_islands import prune_crossings
        if islands or guide or profile or line or basket:raise ValueError("Use component-specific pass")
        m,skin,fragments=prune_crossings(seq,ang,m,skin)
        save(dest/"islands.json",fragments)
        tick(("intersecting debris",sum(row["removed"] for row in fragments),len(fragments)))
    repaired=False
    if mend:
        from refine_seal import mend as mend_patch,compare_masks
        old=(m,skin)
        m,skin,details=mend_patch(m,skin,tick)
        if details:
            visibility=compare_masks(seq,ang,old,(m,skin))
            tick(("repair mask",visibility["counts"]))
            save(dest/"repair.json",dict(patches=details,visibility=visibility))
            repaired=details[-1]["after"]==0
        del old
        torch.cuda.empty_cache()
    if split:
        from refine_split import refine
        if split<1:raise ValueError("Positive subdivision budget required")
        m,skin=refine(m,skin,split,tick)
    if controls:
        if not precise or not steps:raise ValueError("Adaptive joints require a precision pass")
        from refine_controls import adaptive
        skin,extra=adaptive(seq,ang,m,skin,controls)
        save(dest/"controls.json",extra)
        tick(("patches",len(extra),len(skin.names)))
        torch.cuda.empty_cache()
    if protect:
        from dataclasses import replace
        if (rec["max_pairs"] and not repaired) or any(not name.startswith("Surface.") for name in skin.names[1:]):
            raise ValueError("Protect requires a clean parent with independent surface controls")
        reference=m.copy()
        baseline=replace(skin,weights=skin.weights.copy(),world=skin.world.copy(),pos=skin.pos.copy())
    history=[]
    if steps:
        m,skin,history=optimize(seq,m,skin,ang,tick,steps,polish=True,precise=precise,subdivided=bool(controls or split or settle or guide or profile or (balance and not rec['max_pairs'])),settle=settle,clearance=guard,balance=balance)
        torch.cuda.empty_cache()
    if ease:
        from refine_bend import ease as ease_motion
        skin,details=ease_motion(m,skin,tick,substeps)
        save(dest/"interpolation.json",details)
        torch.cuda.empty_cache()
    from refine_subframe import repair
    m,contacts=repair(m,skin,tick,iterations=125 if rest else 65,include_rest=rest,substeps=substeps)
    if folds:
        from refine_fair import finish
        if protect:raise ValueError("A protected parent has no folds")
        m,skin,details=finish(m,skin,tick,protected=[basket["palm"]] if basket else [])
        save(dest/"fair.json",details)
        from refine_hinges import resolve
        torch.cuda.empty_cache()
        m,skin,hinges=resolve(m,skin,tick,protected=[basket["palm"]] if basket else [])
        save(dest/"hinges.json",hinges)
    if protect:
        from refine_rollback import recover
        torch.cuda.empty_cache()
        m,skin=recover(m,skin,reference,baseline,tick)
    save(dest/"contacts.json",contacts)
    np.savez(dest/"surface.npz",v=m.vertices,f=m.faces)
    skin.save(dest/"skin.npz")
    save(dest/"history.json",history)
    save(dest/"parent.json",dict(version=parent,hash=rec["hashes"]["walk.glb"],steps=steps,precise=precise,split=split,protect=protect,settle=settle,folds=folds,islands=islands,guide=guide,profile=profile,balance=balance,debris=debris,controls=controls,mend=mend,lower=lower,waist=waist,ease=ease,rest=rest,substeps=substeps,all_phases=all_phases))
    if review:
        torch.cuda.empty_cache()
        export(unit,seq,lib,ang,bind,m,skin,prev,dest,tick,all_phases=all_phases)
        if line is not None:
            from refine_thin import evaluate
            before,after=evaluate(lib,seq,line["paths"],prev,dest)
            if before!=line["before"]:raise ValueError("The reference region changed")
            save(dest/"detail.json",dict(radius=line["radius"],before=before,after=after))
            tick(after)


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
    parser.add_argument("--controls",type=int,default=0,help="Split this many high-residual surface controls")
    parser.add_argument("--lower",help="Compatible carrying worker version/name for a waist join")
    parser.add_argument("--waist",nargs=2,type=float,default=(66.,60.),metavar=("UPPER","LOWER"))
    parser.add_argument("--ease",action="store_true",help="Shorten surface joint paths between key poses")
    parser.add_argument("--all-phases",action="store_true",help="Refine the shared texture across all poses")
    parser.add_argument("--substeps",type=int,choices=(4,8,16),default=4,help="Sampling density for contact correction")
    parser.add_argument("--rest",action="store_true",help="Include the unposed mesh in subframe contact correction")
    parser.add_argument("--mend",action="store_true",help="Replace small self-intersecting patches with a checked triangulation")
    parser.add_argument("--debris",action="store_true",help="Audit disconnected intersecting fragments before fitting")
    parser.add_argument("--islands",action="store_true",help="Audit disconnected fragments with --steps 0")
    parser.add_argument("--profile",action="store_true",help="Fit one rigid section to the registered thin pixels")
    parser.add_argument("--balance",type=float,default=0.,help="Pressure on the weakest view in a precision pass")
    parser.add_argument("--guide",action="store_true",help="Stabilize the skin around the tracked line")
    parser.add_argument("--folds",action="store_true",help="Local skin and surface fairing after contact correction")
    parser.add_argument("--settle",action="store_true",help="Small final corrections to an already fitted pose")
    parser.add_argument("--precise",action="store_true")
    parser.add_argument("--export",action="store_true")
    args=parser.parse_args()
    for name in args.names:
        trial(name,args.version,args.parent,args.steps,args.export,args.precise,args.split,args.protect,args.settle,args.folds,args.islands,args.guide,args.profile,args.balance,args.debris,args.controls,args.mend,args.lower,args.waist,args.ease,args.rest,args.substeps,args.all_phases)
