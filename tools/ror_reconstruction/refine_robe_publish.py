"""Replace only the atlas of the validated priest. Require a quieter robe in motion."""
import argparse
import json
import shutil
import numpy as np

from night_hull import native
from night_review import playback,pairs
from night_worker import save,sha
from refine_action_bundle import checked
from refine_cart_views import light
from refine_color import projected_samples,replace_atlas
from refine_contours import gpu
from refine_export import metrics
from refine_pilot_mesh import pilot_mesh,pilotpath
from refine_robe_linen import measure,weave,quality
from refine_silhouette_export import dense_import,validate_export
from refine_silhouette_publish import check_clock,evaluate,accept
from refine_source import ROOT,output_folder,PixelCentre,discover,ASSETS
from rig_gltf import read_glb


def unchanged(model):
    tree,buf=read_glb(model)
    image,=tree["images"]
    stream=image["bufferView"]
    blob=[]
    for i,view in enumerate(tree["bufferViews"]):
        start=view.pop("byteOffset",0)
        if i!=stream:blob.append(buf[start:start+view["byteLength"]])
        else:view.pop("byteLength")
    tree["buffers"][0].pop("byteLength")
    return tree,blob


def check_texture(a,b):
    if not (b["roughness"]<a["roughness"]*.15 and
            b["robe"]["still"]<a["robe"]["still"]*.55 and
            b["robe"]["jumps"]<a["robe"]["jumps"]*.4 and
            b["all"]["motion_error"]<a["all"]["motion_error"]):
        raise ValueError("Insufficient gain in motion or surface smoothness")


def run(src,dest):
    rec=checked(src,"result.json")
    orig=src/"walk.glb"
    seq=PixelCentre(discover(ASSETS)["priest"])
    if rec["source"]!=sha(pilotpath("priest")) or rec["sheet"]!=sha(seq.unit.sheet):
        raise ValueError("Check original model and sheet")
    xyz,tri,uv,rgb,_=playback(orig)
    with np.load(src/"surface.npz") as surf:
        if not np.array_equal(surf["tri"],tri) or not np.array_equal(surf["uv"],uv):
            raise ValueError("Check original layout")
        split=surf["split"]
    base=pilot_mesh("priest")[3]
    rays,_,links=projected_samples(seq,rec["angle"],xyz,tri,uv,rgb,seq.period,
                                   seq.period*32*seq.orbit.canvas_size**2,temporal=True)
    old=measure(gpu(rgb),rays,links)
    colour,seams=weave(base,rays,split,tri,uv)
    new=measure(gpu(colour),rays,links)
    print("robe",old["robe"],new["robe"],"seams",seams,flush=True)
    check_texture(old,new)
    quality(new,seams)
    dest.mkdir(parents=True,exist_ok=False)
    target=dest/"walk.glb"
    replace_atlas(orig,target,colour)
    if unchanged(orig)!=unchanged(target):raise ValueError("Changed geometry or animation")
    after=playback(target)
    if any(not np.array_equal(a,b) for a,b in zip(after,(xyz,tri,uv,colour))):
        raise ValueError("Image, UV or playback mismatch")
    for f in ("surface.npz","correction.npz","skin.npz"):
        shutil.copyfile(src/f,dest/f)
    proof=dict(source=sha(src/"result.json"),before=old,after=new,seams=seams)
    save(dest/"linen.json",proof)
    check_clock(target,seq.period,seq.unit)
    validate_export(dest,"walk")
    lib=native(ROOT)
    values=np.asarray(json.loads((src/"scores.json").read_bytes())["values"])
    previous=values[:,:,1].copy()
    for d in range(32):
        values[d,:,1]=[metrics(a,b) for a,b in pairs(lib,seq,after,rec["angle"],d)]
    if not np.array_equal(previous[:,:,:2],values[:,:,1,:2]):
        raise ValueError("Silhouettes changed")
    summary=evaluate(values)
    print(summary,flush=True)
    if accept(summary)!="accepted":raise ValueError("Failed against the original pilot")
    save(dest/"scores.json",dict(values=values.tolist(),summary=summary))
    dense_import(dest,seq,seq.unit)
    geo=json.loads((dest/"geometry.json").read_bytes())
    if (geo["substeps"]!=16 or len(geo["crossing_pairs"])!=16*seq.period or
            max(geo["crossing_pairs"]) or max(geo["blender_keys"]) or
            geo["topology"]["rest_crossing_pairs"]):
        raise ValueError("Blender recheck failed")
    print("Blender",len(geo["crossing_pairs"]),geo["bones"],geo["loop_error_m"],flush=True)
    rec.update(summary=summary,previous=src.parent.name,previous_hash=sha(src/"result.json"),
               atlas=dict(rec["atlas"],rays=len(rays),method="linen"),
               files={f.name:sha(f) for f in dest.iterdir() if f.is_file()})
    save(dest/"result.json",rec)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source")
    cli.add_argument("dest")
    args=cli.parse_args()
    light()
    run(output_folder(args.source,"priest"),output_folder(args.dest,"priest"))