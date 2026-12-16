"""Preserve verified motion and evaluate one temporal texture across the whole loop."""
import argparse
import shutil
import time
import numpy as np
from scipy.spatial import cKDTree
import torch

from night_hull import native
from night_review import playback
from night_worker import save,sha
from refine_action_bundle import checked
from refine_cart_publish import install
from refine_cart_views import light
from refine_color import samples
from refine_contours import Kernels
from refine_phase_colour import balance,estimate
from refine_phase_motion import replay,smoothness,summary
from refine_silhouette_export import colour_mask,validate_export
from refine_silhouette_fit import editable,read
from refine_silhouette_integer import integer_fit
from refine_silhouette_publish import evaluate
from refine_source import ROOT,ASSETS,PixelCentre,discover,output_folder
from rig_gltf import read_mesh


def restain(unit,folder,dest,weight,rounds,detail=0):
    start=time.monotonic()
    name=unit.name
    record=checked(folder,"result.json")
    earlier=record["phase_reference"]
    parent=output_folder(earlier["version"],name)
    prior=checked(parent,"result.json")
    if (prior["files"]["walk.glb"]!=earlier["digest"] or sha(parent/"result.json")!=earlier["record"]
            or record["source"]!=prior["source"] or record["name"]!=name
            or prior["rig"]!=record["rig"] or record["texture"]["previous"]!=earlier["digest"]):
        raise ValueError("Check prior colour")
    seq=PixelCentre(unit)
    src=output_folder(record["rig"],name)
    with np.load(src/"correction.npz") as p:
        live=editable(p["base"],p["points"],p["shape"])
        tree=cKDTree(p["base"])
    source=folder/"walk.glb"
    pos,_,f,uv,atlas=read_mesh(source)
    seed=read_mesh(parent/"walk.glb")[-1]
    dist,ids=tree.query(pos/seq.orbit.meters_per_pixel)
    if dist.max()>.0004 or len(np.unique(ids))!=len(live):raise ValueError("Weld mismatch")
    allow=colour_mask(len(atlas),uv,f,live[ids])
    rays,raw,links=samples(seq,30,source,rows=seq.period,cap=100000000,temporal=True)
    if not np.array_equal(raw,atlas):raise ValueError("Colour mismatch")
    k=Kernels()
    limit=record["texture"]["limit"]
    before=estimate(k,rays,links,atlas)
    if detail:
        from refine_color import refine
        limit=detail
        raw=refine(seed,rays,passes=142,diffusion=.006,anchor=.00018,robust_floor=.36)
        init=seed.copy()
        init[allow]=seed[allow]+np.clip(raw[allow].astype(int)-seed[allow],-limit,limit)
    else:init=atlas
    tex=balance(k,rays,links,init,seed,allow,weight,62 if detail else 54,limit)
    if rounds:
        tex=integer_fit(tex,rays,allow,seed,limit,passes=rounds)
    estimate_rgb=estimate(k,rays,links,tex)
    print(name,"GPU",before,estimate_rgb,flush=True)
    count=len(rays)
    del rays,links
    torch.cuda.empty_cache()
    dest.mkdir(parents=True,exist_ok=False)
    target=dest/"walk.glb"
    fixed=install(source,target,atlas,tex,allow)
    validate_export(dest,"walk")
    # install has already verified the content of all non-colour streams.
    # Also compare CPU playback and every single-view mask to the fitted parent.
    old=playback(parent/"walk.glb")
    proposed=playback(target)
    trial=playback(source)
    if not all(np.array_equal(a,b) for a,b in zip(proposed[:3],trial[:3])):
        raise ValueError("Geometry changed")
    del trial
    prior_values=np.asarray(read(parent/"scores.json")["values"])[:,:,1]
    current=np.empty_like(prior_values)
    data=replay(native(ROOT),seq,old,proposed,prior_values,current)
    scores=np.asarray(read(folder/"scores.json")["values"])
    if not np.array_equal(scores[:,:,1,:2],current[:,:,:2]):raise ValueError("Post-colour mask mismatch")
    scores[:,:,1]=current
    for f in record["files"]:
        if f not in ("transitions.npy","scores.json","walk.glb","walk.validation.json"):shutil.copyfile(folder/f,dest/f)
    save(dest/"scores.json",dict(values=scores.tolist()))
    np.save(dest/"transitions.npy",data)
    record.update(summary=evaluate(scores),upgrade=evaluate(np.stack([prior_values,current],2)),
        temporal=dict(all=summary(data),seam=summary(data[:,[-1]]),before=smoothness(parent),after=smoothness(dest)),
        polished=dict(version=folder.parent.name,record=sha(folder/"result.json"),weight=weight,rounds=rounds,detail=detail,
                      observed=count,gpu_before=before,gpu_after=estimate_rgb,fixed_views=fixed,
                      changed=int(np.any(tex!=atlas,axis=2).sum()),seconds=time.monotonic()-start))
    record["texture"].update(limit=limit,temporal_weight=weight)
    record["texture"]["changed"]=int(np.any(tex!=seed,axis=2).sum())
    record["texture"]["pixels"]=int(np.any(tex!=read_mesh(folder/"surface.glb")[-1],axis=2).sum())
    record["files"]={f.name:sha(f) for f in dest.iterdir() if f.is_file()}
    save(dest/"result.json",record)
    print(name,"new vs previous",record["upgrade"],record["temporal"]["all"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("models")
    parser.add_argument("output")
    parser.add_argument("names",nargs="+")
    parser.add_argument("--weight",type=float,default=.075)
    parser.add_argument("--rounds",type=int,default=1)
    parser.add_argument("--detail",type=int,default=0,help="Reinitialise from the prior release with this channel bound")
    args=parser.parse_args()
    if not 0<=args.detail<=85:parser.error("Check colour bound")
    light()
    units=discover(ASSETS)
    for name in args.names:
        src=output_folder(args.models,name)
        dest=output_folder(args.output,name)
        if dest.exists():
            proof=checked(dest,"result.json")["polished"]
            if (proof["record"]!=sha(src/"result.json") or proof["weight"]!=args.weight
                    or proof["rounds"]!=args.rounds or proof.get("detail",0)!=args.detail):raise ValueError("Stale result")
            continue
        restain(units[name],src,dest,args.weight,args.rounds,args.detail)