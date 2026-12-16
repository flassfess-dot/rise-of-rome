"""Fit one time-independent colour atlas in the presence of a separate empty-cart lining."""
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
from refine_cart_publish import pixels,install
from refine_cart_views import light
from refine_color import samples
from refine_contours import Kernels
from refine_phase_colour import estimate,balance
from refine_phase_motion import replay,summary
from refine_silhouette_export import colour_mask,validate_export
from refine_silhouette_fit import read
from refine_silhouette_publish import evaluate,check_clock
from refine_source import ROOT,ASSETS,PixelCentre,discover,output_folder
from rig_gltf import read_mesh,read_glb

MODELS=("assembly","cart","driver","walk")


def common(visible,clean,selected):
    if (visible.shape!=clean.shape or selected.shape!=visible.shape[:2] or visible.shape[2:]!=(3,)
            or selected.dtype!=bool or not np.any(visible!=clean)):
        raise ValueError("Check empty cart lining")
    return selected&np.all(clean==visible,axis=2)


def paint(folder,seq,weight,limit,driver=False):
    source=folder/"walk.glb"
    pos,_,f,uv,atlas=read_mesh(source)
    clean=pixels(*read_glb(folder/"cart.glb"))
    with np.load(folder/"correction.npz") as pack:v=pack["base"]
    with np.load(folder/"standing.npz") as data:tag=data["roles"]
    dist,weld=cKDTree(v).query(pos/seq.orbit.meters_per_pixel)
    if dist.max()>.0004 or len(np.unique(weld))!=len(v):raise ValueError("Check seam")
    active=np.char.startswith(tag,"Horse")|np.isin(tag,["Driver","Hitch","Brace","Frame","Body","Rail","Deck","Upright","Trim"])
    allowed=colour_mask(len(atlas),uv,f,active[weld])
    allow=common(atlas,clean,allowed)
    if driver:
        # Keep the separate empty cart pristine. Permit a different tone
        # only on the occupied side, in the footprints of well faces.
        inner=colour_mask(len(atlas),uv,f,(tag=="Body")[weld])&~np.all(clean==atlas,axis=2)
        allow|=inner
    rays,raw,links=samples(seq,30,source,rows=seq.period,cap=100000000,temporal=True)
    if not np.array_equal(raw,atlas):raise ValueError("Input texture mismatch")
    k=Kernels()
    before=estimate(k,rays,links,atlas)
    tex=balance(k,rays,links,atlas,atlas,allow,weight,54,limit)
    if driver:
        # Keep folds, legs and the sash smooth after the separate cloth pass.
        lower=(tag=="Driver")&(v[:,2]<140.)
        cloth=colour_mask(len(atlas),uv,f,lower[weld])&allow
        tex[cloth]=np.clip(tex[cloth].astype(int),atlas[cloth].astype(int)-9,atlas[cloth].astype(int)+9)
    stats=dict(weight=weight,limit=limit,observed=len(rays),links=int((links[:,1]>=0).sum()),
               gpu_before=before,gpu_after=estimate(k,rays,links,tex),changed=int(np.any(tex!=atlas,axis=2).sum()))
    print("colour",stats,flush=True)
    return atlas,clean,allow,tex,stats


def deliver(folder,dest,unit,weight,limit,*,driver=False):
    start=time.monotonic()
    manifest="bundle.json" if driver else "result.json"
    record=checked(folder,manifest)
    if driver and record["driver"]["influences"]["shared"]:raise ValueError("Check driver support")
    parent=output_folder(record["parent"],unit.name)
    prior=checked(parent,"result.json")
    if (record["name"]!=unit.name or record["source"]!=prior["files"]["assembly.glb"]
            or record.get("balance") or unit.name not in ("chariot","chariot_archer","scythed_chariot")):
        raise ValueError("Check geometry chain")
    seq=PixelCentre(unit)
    atlas,clean,allow,tex,stats=paint(folder,seq,weight,limit,driver)
    torch.cuda.empty_cache()
    dest.mkdir(parents=True,exist_ok=False)
    parts=read(folder/"parts.json")
    split=read(folder/"split.json")
    fixed={}
    for stem in MODELS:
        source=folder/(stem+".glb")
        target=dest/source.name
        base=clean if stem=="cart" else atlas
        result=base.copy()
        change=common(atlas,clean,allow) if driver and stem=="cart" else allow
        result[change]=tex[change]
        # Check every byte except the colour map and offsets affected by its size.
        fixed[stem]=install(source,target,base,result,change)
        validate_export(dest,stem)
        check_clock(target,seq.period,unit)
        if stem in split["objects"]:split["objects"][stem]["sha256"]=sha(target)
    save(dest/"parts.json",dict(parts,source=sha(dest/"walk.glb"),output=sha(dest/"assembly.glb")))
    save(dest/"split.json",dict(split,source=sha(dest/"assembly.glb")))
    old=playback(parent/"walk.glb")
    proposed=playback(dest/"walk.glb")
    base=playback(folder/"walk.glb")
    if not all(np.array_equal(a,b) for a,b in zip(proposed[:3],base[:3])):
        raise ValueError("Geometry changed")
    del base
    values=np.asarray(read(folder/"scores.json")["values"])
    current=np.empty_like(values[:,:,1])
    data=replay(native(ROOT),seq,old,proposed,values[:,:,0],current,retopology=bool(record.get("brush")))
    if not np.array_equal(values[:,:,1,:2],current[:,:,:2]):raise ValueError("Changed silhouette")
    stats.update(before=sha(folder/manifest),version=folder.parent.name,views_verified=fixed,
                 change=evaluate(np.stack([values[:,:,1],current],2)))
    values[:,:,1]=current
    stages=dict(all=summary(data),seam=summary(data[:,[-1]]))
    # Geometry, rig, auxiliary references and validation of physical motion remain valid
    # because the checked byte streams, decoded trajectories and silhouettes are identical.
    save(dest/"scores.json",dict(values=values.tolist()))
    np.save(dest/"transitions.npy",data)
    for f in record["files"]:
        if not (dest/f).exists():shutil.copyfile(folder/f,dest/f)
    record.update(summary=evaluate(values),balance=stats,temporal=stages,seconds=time.monotonic()-start)
    record["files"]={p.name:sha(p) for p in dest.iterdir() if p.is_file()}
    if driver:record["rig"]=dest.parent.name
    save(dest/manifest,record)
    print("compared",record["summary"],stages,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("source","output"):parser.add_argument(key)
    parser.add_argument("--unit",default="chariot_archer")
    parser.add_argument("--weight",type=float,required=True)
    parser.add_argument("--limit",type=int,default=18)
    parser.add_argument("--driver",action="store_true")
    args=parser.parse_args()
    light()
    unit=discover(ASSETS)[args.unit]
    deliver(output_folder(args.source,unit.name),output_folder(args.output,unit.name),unit,args.weight,args.limit,driver=args.driver)