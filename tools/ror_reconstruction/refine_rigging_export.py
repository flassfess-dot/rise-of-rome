"""Bake only the new and deformed areas and measure the actual imported animation."""
import argparse
import shutil

import numpy as np
import torch
import trimesh

from night_hull import native
from night_review import playback,pairs
from night_worker import save,sha
from refine_action_bundle import checked
from refine_cart_views import light
from refine_color import projected_samples,refine,replace_atlas
from refine_deform import replay_error
from refine_export import metrics
from refine_fit import Skin
from refine_rigging_sources import NAME
from refine_silhouette_export import colour_mask,validate_export,dense_import
from refine_silhouette_publish import read,evaluate,check_clock
from refine_source import ROOT,ASSETS,discover,PixelCentre,output_folder
from refine_tail_glb import encode
from rig_gltf import read_mesh


def bake(seq,dest,source,chart,rgb):
    prior=read_mesh(source)[-1]
    texture=np.pad(prior,((0,256),(0,256),(0,0)),mode="edge")
    texture[:360,1038:1122]=[86,57,31]
    texture[289:347,1038:1122]=[97,77,65]
    texture[:360,1122:]=rgb
    xyz,faces,uv,_,_=playback(dest/"surface.glb")
    region=chart["region"][chart["split"]]
    if not np.array_equal(faces,chart["tri"]):raise ValueError("Check texture seam mapping")
    allow=colour_mask(len(texture),uv,faces,region)
    # Keep occluders for the depth test, omitting only their texture samples.
    live=region[faces].all(1)
    if not live.any():raise ValueError("No visible canvas")
    remap=faces.copy().astype(int)
    remap[~live]+=len(region)
    rays,_=projected_samples(seq,30,np.concatenate([xyz,xyz],axis=1),remap,
        np.vstack([uv,np.full_like(uv,-1.)]),texture,seq.period,15_000_000)
    print("bake",len(rays),int(allow.sum()),flush=True)
    colors=refine(texture,rays,passes=45,diffusion=.03,anchor=.001,robust_floor=1.)
    full=np.zeros_like(allow)
    full[:,1024:]=True
    # Keep the protected bilinear footprints of every old part exact.
    prior_pixels=allow&~full
    texture[prior_pixels]=texture[prior_pixels]+np.clip(
        colors[prior_pixels].astype(int)-texture[prior_pixels],-58,58)
    texture[allow&full]=colors[allow&full]
    replace_atlas(dest/"surface.glb",dest/"walk.glb",texture)
    saved=read_mesh(dest/"walk.glb")[-1]
    if not np.array_equal(prior[~allow[:1024,:1024]],saved[:1024,:1024][~allow[:1024,:1024]]):
        raise ValueError("Changed protected texture")
    return dict(pixels=int(allow.sum()),rays=len(rays),updated=int(np.any(prior!=saved[:1024,:1024],axis=2).sum()))


def summary(seq,parent,dest,unit):
    dense_import(dest,seq,unit)
    geo=read(dest/"geometry.json")
    print("Blender",geo["topology"],geo["corrective"],max(geo["crossing_pairs"]),flush=True)
    if (len(geo["crossing_pairs"])!=16*seq.period or max(geo["crossing_pairs"])
            or geo["topology"]["rest_crossing_pairs"] or geo["loop_error_m"]>1.e-5
            or geo["bones"]!=251 or geo["corrective"]["position_error_px"]>.008):
        raise ValueError("Invalid Blender motion")
    lib=native(ROOT)
    data=playback(dest/"walk.glb")
    before=np.asarray(read(parent/"scores.json")["values"])[:,:,1]
    after=np.array([[metrics(a,b) for a,b in pairs(lib,seq,data,30,d)] for d in range(32)])
    values=np.stack([before,after],axis=2)
    if values.shape!=(32,30,2,3):raise ValueError("Expected 960 paired measurements")
    save(dest/"scores.json",dict(values=values.tolist()))
    return evaluate(values)


def run(model,dest):
    record=checked(model,"build.json")
    parent=output_folder(record["parent"],NAME)
    checked(parent,"result.json")
    if record["source"]!=sha(parent/"result.json"):raise ValueError("Changed model")
    unit=discover(ASSETS)[NAME]
    seq=PixelCentre(unit)
    with np.load(model/"correction.npz") as packet:pack=dict(packet)
    with np.load(model/"surface.npz") as stream:chart=dict(stream)
    skin=Skin.load(model/"skin.npz")
    mesh=trimesh.Trimesh(pack["base"],chart["f"],process=False)
    dest.mkdir(parents=True,exist_ok=False)
    for leaf in ("correction.npz","surface.npz","skin.npz"):shutil.copyfile(model/leaf,dest/leaf)
    original=parent/"walk.glb"
    scale=float(pack["scale"])
    encode(original,dest/"surface.glb",mesh,skin,pack["shape"],chart["split"],chart["tri"],chart["uv"],scale)
    texture=bake(seq,dest,original,chart,record["rgb"])
    torch.cuda.empty_cache()
    validate_export(dest,"walk")
    check_clock(dest/"walk.glb",seq.period,unit)
    gap=replay_error(dest/"walk.glb",mesh,scale,pack["points"])
    print("replay",gap,texture,flush=True)
    if not gap<.008:raise ValueError("GLB drift")
    stats=summary(seq,parent,dest,unit)
    save(dest/"result.json",dict(name=NAME,parent=record["parent"],source=sha(original),
        solution=model.parent.name,build=sha(model/"build.json"),summary=stats,texture=texture,replay=gap,
        files={f.name:sha(f) for f in dest.iterdir() if f.is_file()}))
    print(stats,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("dest")
    args=parser.parse_args()
    light()
    run(output_folder(args.model,NAME),output_folder(args.dest,NAME))