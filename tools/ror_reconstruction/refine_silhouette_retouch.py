"""Evaluate a second robust atlas fit. Inherit geometry checks only for byte-identical motion."""
import argparse
import shutil
import numpy as np
from scipy.spatial import cKDTree
import torch

from night_hull import native
from night_review import playback,pairs
from night_worker import save,sha
from refine_asset_diagnose import entries
from refine_cart_publish import install
from refine_cart_views import light
from refine_color import samples,refine
from refine_export import metrics
from refine_silhouette_fit import editable,read,inputs
from refine_silhouette_export import colour_mask,validate_export
from refine_source import ASSETS,ROOT,discover,output_folder
from rig_gltf import read_mesh


def restain(row,unit,folder,dest,detail=False,integer=False):
    record=read(folder/"result.json")
    src,seq,cart=inputs(row,unit)
    if cart or row[-1]!=record["source"] or any(sha(folder/f)!=h for f,h in record["files"].items()):
        raise ValueError("Check prior export")
    if (src/"correction.npz").is_file():
        with np.load(src/"correction.npz") as original:
            vertex=original["base"]
            moving=editable(vertex,original["points"],original["shape"])
    else:
        from refine_silhouette_basis import initialize
        from refine_polish import load_surface
        scale=seq.orbit.meters_per_pixel
        original,moving=initialize(src,load_surface(src,scale),scale)
        vertex=original["base"]
    mesh=folder/"surface.glb"
    xyz,_,faces,uv,_=read_mesh(mesh)
    gap,weld=cKDTree(vertex).query(xyz/seq.orbit.meters_per_pixel)
    if gap.max()>.0004 or len(np.unique(weld))!=len(vertex):raise ValueError("Incorrect weld")
    rays,raw=samples(seq,30,mesh,rows=seq.period,cap=seq.period*32*seq.orbit.canvas_size**2)
    mask=colour_mask(len(raw),uv,faces,moving[weld])
    if detail:
        proposed=refine(raw,rays,passes=184,diffusion=.006,anchor=.00018,robust_floor=.36)
    else:
        proposed=refine(raw,rays,passes=118,diffusion=.02,anchor=.0006,robust_floor=.68)
    limit=82 if detail else 55
    count=len(rays)
    paint=raw.copy()
    paint[mask]=raw[mask]+np.clip(proposed[mask].astype(int)-raw[mask],-limit,limit)
    if integer:
        from refine_silhouette_integer import integer_fit
        paint=integer_fit(paint,rays,mask,raw,limit)
    del rays
    torch.cuda.empty_cache()
    source=folder/"walk.glb"
    before=playback(source)
    if np.any(raw[~mask]!=before[3][~mask]):raise ValueError("Reference protected mask differs")
    dest.mkdir(parents=True,exist_ok=False)
    target=dest/"walk.glb"
    fixed=install(source,target,before[3],paint,mask)
    validate_export(dest,"walk")
    after=playback(target)
    if not all(np.array_equal(a,b) for a,b in zip(before[:3],after[:3])):
        raise ValueError("Changed geometry or UV")
    lib=native(ROOT)
    new=np.array([[metrics(a,b) for a,b in pairs(lib,seq,after,30,d)] for d in range(32)])
    scores=np.asarray(read(folder/"scores.json")["values"])
    if not np.array_equal(new[:,:,:2],scores[:,:,1,:2]):raise ValueError("Silhouette changed")
    old,best,now=[float(x.mean()) for x in (scores[:,:,0,2],scores[:,:,1,2],new[:,:,2])]
    for f in record["files"]:
        if f not in ("scores.json","walk.glb","walk.validation.json"):shutil.copyfile(folder/f,dest/f)
    scores[:,:,1,2]=new[:,:,2]
    save(dest/"scores.json",dict(values=scores.tolist()))
    record["summary"]["after"]["mae"]=now
    record["summary"]["better_rgb"]=int((new[:,:,2]<scores[:,:,0,2]).sum())
    record["texture"]=dict(checked=sha(folder/"result.json"),reviewed=sha(source),
                           observed=count,pixels=int(np.any(paint!=raw,axis=2).sum()),
                           limit=limit,detail=detail,integer=integer,before=best,after=now,fixed_views=fixed)
    record["files"]={f:sha(dest/f) for f in record["files"]}
    save(dest/"result.json",record)
    print(unit.name,"original / first / second",old,best,now,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("baseline")
    parser.add_argument("previous")
    parser.add_argument("output")
    parser.add_argument("names",nargs="+")
    parser.add_argument("--detail",action="store_true")
    parser.add_argument("--integer",action="store_true")
    args=parser.parse_args()
    light()
    rows={r[0]:r for r in entries(args.baseline)[1]}
    units=discover(ASSETS)
    for name in args.names:
        restain(rows[name],units[name],output_folder(args.previous,name),output_folder(args.output,name),args.detail,args.integer)