"""Fit and independently audit light 3D corrective shapes on a single skinned model."""
import argparse
import json
import os
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

from night_hull import native
from night_review import playback
from night_worker import save,sha,throttle
from refine_color import refine,replace_atlas,samples
from refine_correct import solve,schedule
from refine_correct_glb import write_shapes
from refine_dense import inspect,rest_count,result as dense_result
from refine_export import assess
from refine_fit import Skin
from refine_guard_correct import guard
from refine_polish import load_surface,validate_parent
from refine_shape import previous
from refine_source import PixelCentre,ASSETS,ROOT,discover,output_folder
from refine_suite import verified,require_plain_surface
from rig_gltf import read_mesh


def replay_error(path,mesh,scale,points):
    dist,ids=cKDTree(mesh.vertices).query(read_mesh(path)[0]/scale)
    if dist.max()>.0004 or len(np.unique(ids))!=len(mesh.vertices):raise ValueError("Vertex mismatch")
    actual=playback(path)[0]/scale
    expected=points[:,ids]
    if actual.shape!=expected.shape:raise ValueError("Inconsistent vertex count")
    return float(np.linalg.norm(actual-expected,axis=2).max())


def source(src,unit,resurface=False,turn=False,attached=False):
    if not verified(src):raise ValueError("Invalid input")
    if attached:
        from refine_attachment import layout
        layout(src)
    else:
        require_plain_surface(src)
        if (src/"basket.json").is_file():raise ValueError("Needs a rigid carried-object constraint")
    rec=json.loads((src/"report.json").read_bytes())
    geo=json.loads((src/"geometry.json").read_bytes())
    seq=PixelCentre(unit)
    prev,_=previous(unit)
    if (rec["name"]!=unit.name or json.loads(json.dumps(seq.manifest()))!=rec["registration"]
            or sha(prev/"walk.glb")!=rec["previous_hash"]):raise ValueError("References changed")
    rest=rest_count(ROOT/"experiments",rec["topology"],rec["hashes"]["walk.glb"]) if turn else 0
    dense=dense_result(ROOT/"experiments",rec["hashes"]["walk.glb"],geo["crossing_pairs"],rest)
    if not dense or dense["substeps"]!=16 or (dense["peak"] and not resurface):
        raise ValueError("Requires a clean 16-way audit")
    if resurface and not dense["peak"]:raise ValueError("No crossing to refit")
    return rec,seq,prev


def trial(unit,version,parent,options,split=None,queue=False,resurface=False,turn=False,fold=None,diagonals=None,stride=None,hoof=False,rider=False,attached=False,rich=False,spokes=None,retain=None,impact=None,edges=None,prune=False,gap=None,radius=16,collapse=None):
    start=time.monotonic()
    name=unit.name
    def tick(v):print(name,round(time.monotonic()-start,1),v,flush=True)
    src=output_folder(parent,name)
    dest=output_folder(version,name)
    if dest.exists() and (not queue or (dest/"report.json").exists()):raise FileExistsError(dest)
    if queue and (dest/"parent.json").exists():
        plan=json.loads((dest/"parent.json").read_bytes())
        if plan["version"]!=parent or plan["hash"]!=sha(src/"walk.glb"):raise ValueError("Different source on resume")
    if radius!=16 and (not gap or not 1<=radius<=192):raise ValueError("Expected a bounded contact window")
    if gap is not None and (not impact or prune or not 1.e-5<=gap<=.02):
        raise ValueError("Provide a small separation for an interval repair")
    if prune and (not impact or edges):raise ValueError("Prune only a standalone contact shell")
    if collapse and (not impact or attached or prune or gap):raise ValueError("Requires a plain local contact")
    if edges and not impact:raise ValueError("Turn edges only for intermediate contacts")
    if retain and (not attached or spokes or queue):raise ValueError('Retain a detail in attached mode, outside the queue')
    if spokes and not attached:raise ValueError("Adjust spokes in attached mode")
    if diagonals and fold is None:raise ValueError("Requires a fold repair")
    if sum((turn,resurface,fold is not None,stride is not None,hoof,rider,attached))>1:raise ValueError("Choose only one patch method")
    resurface=resurface or rider or hoof or turn or fold is not None
    if impact and (resurface or stride or queue or retain):
        raise ValueError("Requires a plain surface and an independent replay")
    if (resurface or stride or spokes) and queue:raise ValueError("Refit requires independent validation")
    report,seq,prev=source(src,unit,resurface or bool(stride),turn or rider or bool(stride),attached)
    scale=seq.orbit.meters_per_pixel
    angle=report["angle"]
    mesh=load_surface(src,scale)
    skin=Skin.load(src/"skin.npz")
    validate_parent(src,mesh,skin,scale)
    split_info=None
    levels=[]
    anchors=None
    locked=None
    if attached:
        from refine_attachment import setup
        plan=setup(seq,src,mesh,skin)
        locked=plan["locked"]
        if impact and (plan["kind"]!="basket" or not edges or prune or gap or spokes):
            raise ValueError("Expected local body edge swaps with a protected basket")
        if spokes:
            from refine_spokes import reshape
            if plan["kind"]!="axle":raise ValueError("Expected rigid wheels")
            input_mesh,input_rig=mesh,skin
            mesh,section=reshape(src,seq,input_mesh,skin,report["bind"],spokes)
            changed=np.any(mesh.vertices!=input_mesh.vertices,axis=1)
            if np.any(~np.isin(np.flatnonzero(changed),plan["rigid"])):raise ValueError("Body changed")
            plan["original"]=dict(vertices=plan["vertices"],positions=plan["positions"])
            plan.update(vertices=mesh.vertices[locked],positions=skin.points(mesh.vertices)[:,locked],section=section)
            wheel_mesh=mesh
            tick(("section",section))
        tick(("attachment",plan["kind"],len(plan["rigid"]),len(locked)))
    if resurface:
        from refine_resurface import extract,Anchors,footprint
        from refine_subdivide import write_split
        if rider:
            from refine_rider import refit
            mesh,skin,detail=refit(seq,angle,mesh,skin,tick,src,report["bind"])
            turned=mesh,skin
            locked=detail["locked"]
        elif hoof:
            from refine_hoof import refit
            from refine_stride import save_pose
            before,mesh,skin,detail=refit(seq,angle,mesh,skin,tick,src)
            turned=mesh,skin
        elif fold is not None:
            from refine_fold import ease
            before,mesh,skin,detail=ease(seq,angle,mesh,skin,tick,fold,diagonals)
            turned=mesh,skin
        elif turn:
            from refine_turn import orient
            before=mesh
            mesh,skin,detail=orient(seq,angle,mesh,skin,tick)
            turned=mesh,skin
            locked=detail["vertices"]
        else:
            mesh,skin,detail=extract(seq,angle,mesh,skin,tick)
            levels.append((mesh,skin,None))
        pins=detail.get("fit_pins",detail["pins"])
        if pins:anchors=Anchors(seq,angle,pins)
        torch.cuda.empty_cache()
    if stride:
        from refine_stride import refit,save_pose
        from refine_subdivide import write_split
        before,mesh,skin,track=refit(seq,angle,mesh,skin,tick,stride)
        turned=mesh,skin
        torch.cuda.empty_cache()
    if split:
        from refine_subdivide import subdivide,write_split
        stages=[]
        for settings in split:
            mesh,skin,inserted_edges,report_split=subdivide(mesh,skin,tick,locked=locked,rest_scale=scale,**settings)
            levels.append((mesh,skin,inserted_edges))
            stages.append(report_split)
            torch.cuda.empty_cache()
        split_info=dict(stages=stages,original=stages[0]["original"],samples=seq.period*16,
                        inserted=sum(r["inserted"] for r in stages),
                        maximum_px=sum(r["maximum_px"] for r in stages),tolerance=sum(r["tolerance"] for r in stages))
    tick(("corrective",parent,options))
    if impact:
        from refine_retain import resume
        from refine_impact import refit
        prior=output_folder(impact,name)
        initial,history,best,digest=resume(seq,src,prior,mesh,skin,options,split_info,contacts=True)
        before_contact=mesh
        mesh,skin,initial,shapes,interval,times=refit(mesh,skin,initial,options["maximum"],edges,tick,seq if prune else None,gap=gap,radius=radius,
                                                          rigid=plan["rigid"] if attached else None,collapse=collapse)
        if prune:
            from refine_subdivide import write_split
            levels.append((mesh,skin,None))
        interval.update(solve=impact,hash=digest)
    elif retain:
        from refine_retain import changes,recover
        prior=output_folder(retain,name)
        shapes,history,best,retained=recover(seq,src,prior,mesh,skin,plan,options,split_info,tick)
    else:
        shapes,history,best=solve(seq,angle,mesh,skin,tick,anchors=anchors,locked=locked,**options)
    if anchors is not None and not turn:
        refine_patch=anchors.spread if diagonals else anchors.refine
        shapes=refine_patch(mesh,skin,shapes,options["maximum"],tick)
    if rider or attached:shapes[:,locked]=0.
    shapes,points,bounds=guard(mesh,skin,shapes,tick,gradual=bool(split_info or resurface or stride),
                               locked=locked if rider or attached else None)
    if impact:
        from refine_impact import check
        check(mesh,skin,shapes,initial,interval,times,tick,rigid=plan['rigid'] if attached else None)
    if (rider or attached) and np.any(shapes[:,locked]):raise ValueError("Rigid component cannot deform")
    if anchors is not None:
        from refine_contours import gpu
        distances=anchors.distance(gpu(points))
        if diagonals and distances.max()>=0.:
            shapes,points,bounds=anchors.merge(mesh,skin,shapes,points,options["maximum"],tick)
            distances=anchors.distance(gpu(points))
        tick(('coverage',int((distances>=0.).sum()),float(distances.max())))
        if distances.max()>=0.:raise ValueError('Missing reference pixels')
    if turn:
        if np.any(shapes[:,locked]):raise ValueError("Shape correction altered the component")
        if mesh.body_count!=before.body_count:raise ValueError("Component count changed")
    weights=schedule(seq.period,len(shapes))
    torch.cuda.empty_cache()
    dest.mkdir(parents=True,exist_ok=queue)
    ref=dict(version=parent,hash=report["hashes"]["walk.glb"])
    save(dest/"parent.json",ref)
    save(dest/"history.json",history)
    np.savez(dest/"surface.npz",v=mesh.vertices,f=mesh.faces)
    skin.save(dest/"skin.npz")
    np.savez(dest/"correction.npz",points=points,base=mesh.vertices,scale=scale,weights=weights,shape=shapes)
    base=dest/"unpainted.glb"
    original=src/"walk.glb"
    if spokes:
        from refine_crease import write_rest
        folder=dest/"section"
        folder.mkdir()
        write_rest(original,folder/"walk.glb",scale,input_mesh,wheel_mesh)
        validate_parent(folder,wheel_mesh,input_rig,scale)
        original=folder/"walk.glb"
    if turn or fold is not None or stride or hoof:
        from refine_crease import write_rest
        from refine_rebind import save_track
        folder=dest/"oriented"
        folder.mkdir()
        if fold is not None or stride or hoof:
            swaps=detail["track"].get("swaps") if fold else None
            write_split(original,folder/"trim.glb",scale,before,turned[1],None,swaps=swaps)
            original=folder/"trim.glb"
        write_rest(original,folder/"bind.glb",scale,before,turned[0])
        if hoof:save_pose(folder/"bind.glb",folder/"walk.glb",scale,turned[1],detail["track"])
        elif stride:save_pose(folder/"bind.glb",folder/"walk.glb",scale,turned[1],track)
        else:save_track(folder/"bind.glb",folder/"walk.glb",scale,turned[1],detail["track"])
        validate_parent(folder,*turned,scale)
        original=folder/"walk.glb"
    if rider:
        from refine_rider import bake_rig
        folder=dest/"oriented"
        bake_rig(seq,angle,report["bind"],folder,unit,*turned,detail)
        validate_parent(folder,*turned,scale)
        original=folder/"walk.glb"
    if levels:
        for index,(surface,rig,inserted_edges) in enumerate(levels):
            folder=dest/f"refined_{index}"
            folder.mkdir(exist_ok=queue)
            write_split(original,folder/"walk.glb",scale,surface,rig,inserted_edges)
            validate_parent(folder,surface,rig,scale)
            original=folder/"walk.glb"
    if collapse:
        from refine_subdivide import write_split
        folder=dest/"contracted"
        folder.mkdir()
        write_split(original,folder/"walk.glb",scale,mesh,skin,None,swaps=interval["turns"],
                    contraction=(before_contact,interval.pop("_mapping")))
        validate_parent(folder,mesh,skin,scale)
        original=folder/"walk.glb"
    elif edges:
        from refine_impact import write_turns
        folder=dest/"retriangulated"
        folder.mkdir()
        write_turns(original,folder/"walk.glb",scale,mesh,interval["turns"])
        validate_parent(folder,mesh,skin,scale)
        original=folder/"walk.glb"
    write_shapes(original,base,scale,mesh,shapes,weights)
    tick("Retaining UVs and refining the shared texture")
    rays,raw=samples(seq,angle,base,rows=seq.period,cap=12_000_000,
                     patches=detail["positions"] if resurface else None)
    if resurface or stride or attached or rich:
        tex=refine(raw,rays,passes=90,diffusion=.045,anchor=.003,robust_floor=1.6)
    else:
        tex=refine(raw,rays,passes=18,diffusion=.08,anchor=.08)
    replace_atlas(base,dest/"walk.glb",tex)
    del rays
    torch.cuda.empty_cache()
    error=replay_error(dest/"walk.glb",mesh,scale,points)
    if not error<=.008:raise ValueError(f"Incorrect replay at keys: {error}")
    extra={}
    if impact:
        interval["output"]=sha(dest/"walk.glb")
        if attached:
            from refine_impact import confirm_rigid
            confirm_rigid(dest,unit.ms,interval)
        if prune:
            from refine_impact import masks
            interval["shell"]["identical_masks"]=masks(seq,prior,dest)
        extra["interval"]=interval
    if rich:extra["texture"]=dict(passes=90,diffusion=.045,anchor=.003,robust_floor=1.6)
    if attached:
        from refine_attachment import audit as check_item
        extra["attachment"]=check_item(seq,src,prev,dest,mesh,skin,plan,shapes)
        extra["texture"]=dict(passes=90,diffusion=.045,anchor=.003,robust_floor=1.6)
        tick(("attachment",extra["attachment"]))
    if retain:
        retained["after"]=changes(seq,src,dest)
        if retained["after"]["lost"]:raise ValueError("Reference support still missing")
        extra["retained"]=retained
        tick(("retained",retained))
    if stride:
        extra["stride"]=dict(track,source=ref["hash"],output=sha(dest/"walk.glb"))
        extra["texture"]=dict(passes=90,diffusion=.045,anchor=.003,robust_floor=1.6)
    if resurface:
        audit=footprint(native(ROOT),seq,angle,src/"walk.glb",dest/"walk.glb",detail)
        if rider:
            from refine_rider import verify_rider
            audit["rider"]=verify_rider(seq,src,dest,detail)
        if hoof:
            from refine_hoof import verify_hoof
            audit["hoof"]=verify_hoof(seq,angle,src/"walk.glb",dest/"walk.glb",detail)
            save(dest/"track.json",detail["track"])
        if fold is not None:
            audit["fold"]=detail["fold"]
            save(dest/"track.json",detail["track"])
        if turn:
            audit["orientation"]=detail["turn"]
            audit["orientation"]["frozen"]=True
            save(dest/"track.json",detail["track"])
        tick(("patch",audit))
        extra["surface_patch"]=audit
        extra["texture"]=dict(passes=90,diffusion=.045,anchor=.003,robust_floor=1.6,focus=1.42)
    save(dest/"corrective.json",dict(parent=ref,options=options,selected_step=best,**extra,
         knots=len(shapes),samples=seq.period*16,guard=bounds,split=split_info,replay_px=error,
         mean_px=float(np.linalg.norm(shapes,axis=-1).mean())))
    assess(unit,seq,native(ROOT),angle,report["bind"],skin,prev,dest,tick,4,True)
    if not queue:inspect(version+"/"+name,unit,16)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--prune-contact",action="store_true",help="Require proof of zero unique coverage before removing a tiny colliding shell")
    parser.add_argument("--gap-radius",type=int,default=16,help="Local sampling radius in 1/1024 of a key interval")
    parser.add_argument("--gap",type=float,help="Fit minimum local changes with a target separation in source pixels")
    parser.add_argument("--collapse",type=int,action="append",nargs=2,metavar=("I","J"),help="Contract a short edge at a confirmed transient contact")
    parser.add_argument("--impact",metavar="VERSION",help="Reopen a checked solve for contacts between ordinary sample times")
    parser.add_argument("--edge",dest="edges",type=int,action="append",nargs=2,metavar=("I","J"),help="Swap a UV-continuous diagonal in the refined mesh")
    parser.add_argument("--retain",metavar="VERSION",help="Ease moving supports lost in a checked correction of this same parent")
    parser.add_argument("--spokes",type=float,nargs=2,metavar=("WIDTH","DEPTH"),help="Fit one narrower spoke section before locking both wheels")
    parser.add_argument("--rich",action="store_true",help="Refine shared texture over all phases with a robust colour loss")
    parser.add_argument("--attached",action="store_true",help="Lock the mesh and trajectory of an attached object")
    parser.add_argument("--rider",action="store_true",help="Restore a missing rigid contour and separate the tail and leg")
    parser.add_argument("--hoof",action="store_true",help="Reconstruct a missed foreleg trajectory from multiple views")
    parser.add_argument("--stride",nargs=6,metavar=("SIDE","JOINT","X","Y","Z","SIGMA"),help="Separate an overlapping elbow and smooth a discontinuous knee")
    parser.add_argument("--diagonal",type=int,action="append",nargs=2,metavar=("I","J"),help="Flip a local pair of UV-continuous faces and rebalance skin weights")
    parser.add_argument("--fold",type=float,nargs=4,metavar=("JOINT","X","Y","Z"),help="Ease an isolated local surface control over a fold")
    parser.add_argument("--turn",action="store_true",help="Reorient a small component without removing or deforming it")
    parser.add_argument("--resurface",action="store_true",help="Refit a small intersecting shell on the surrounding surface")
    parser.add_argument("--queue",action="store_true",help=argparse.SUPPRESS)
    parser.add_argument("--version",required=True)
    parser.add_argument("--subdivide",type=float,metavar="LENGTH",help="Split stable edges at least this long in source pixels")
    parser.add_argument("--tolerance",type=float,default=.065,help="Maximum midpoint drift in source pixels")
    parser.add_argument("--second",type=float,nargs=2,metavar=("LENGTH","TOLERANCE"),help="Optional second edge pass")
    parser.add_argument("--strict",action="store_true",help="Regularize strain near the hard limit during optimization")
    parser.add_argument("--steps",type=int,default=520)
    parser.add_argument("--knots",type=int,choices=range(4,25),default=16)
    parser.add_argument("--weight",type=float,default=.13)
    parser.add_argument("--focus",type=float,default=1.25)
    parser.add_argument("--maximum",type=float,default=.75)
    parser.add_argument("--rate",type=float,default=.004)
    parser.add_argument("cases",nargs="+",help="version/name")
    args=parser.parse_args()
    if not (.24<=args.maximum<=1 and 0<args.rate<=.02 and args.weight>0 and args.focus>=0):
        parser.error("Invalid solver parameters")
    device=os.environ.get("CUDA_VISIBLE_DEVICES")
    throttle(2)
    if device is None:os.environ.pop("CUDA_VISIBLE_DEVICES",None)
    else:os.environ["CUDA_VISIBLE_DEVICES"]=device
    torch.set_num_threads(1)
    units=discover(ASSETS)
    options={k:v for k,v in vars(args).items() if k not in ("version","cases","subdivide","tolerance","second","queue","resurface","turn","fold","diagonal","stride","hoof","rider","attached","rich","spokes","retain","impact","edges","prune_contact","gap","gap_radius","collapse")}
    split=[] if args.subdivide is None else [dict(length=args.subdivide,tolerance=args.tolerance)]
    if args.second:
        if not split or args.tolerance+args.second[1]>.10:
            parser.error("Two splits require --subdivide with combined tolerance at most 0.1 pixel")
        split.append(dict(length=args.second[0],tolerance=args.second[1]))
    for case in args.cases:
        parent,key=case.split("/")
        trial(units[key],args.version,parent,options,split,args.queue,args.resurface,args.turn,args.fold,args.diagonal,args.stride,args.hoof,args.rider,args.attached,args.rich,args.spokes,args.retain,args.impact,args.edges,args.prune_contact,args.gap,args.gap_radius,args.collapse)
        torch.cuda.empty_cache()


if __name__=="__main__":
    main()