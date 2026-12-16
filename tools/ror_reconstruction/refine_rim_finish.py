"""Use the archer's existing metal response on split carts, without touching the base colour."""
import argparse
from copy import deepcopy
from io import BytesIO
from shutil import copyfile

import numpy as np
from PIL import Image
from night_worker import save,sha,throttle
from refine_actor_glb import combine
from refine_actor_stage import Stage
from refine_action_bundle import checked
from refine_fit import Skin
from refine_material import material_map,shared_finish
from refine_cart_publish import span
from refine_silhouette_export import run_blender,validate_export
from refine_silhouette_fit import read
from refine_source import output_folder
from rig_gltf import read_glb,save_glb,accessor,TO_GLTF


def chart(local,metal):
    # Other surfaces sample the neutral row, with the original 0.9 roughness.
    uv=np.tile([.5,.75],(len(local),1))
    if metal:
        radius=np.linalg.norm(local[:,1:],axis=1)
        radius=np.where(np.abs(local[:,0])>11.,46.,radius)
        uv[:,0]=np.minimum(radius/50.,.995)
        uv[:,1]=.25
    return uv


def polish(tree,data):
    # Existing shared atlas of the archer. Change the MR image only. Its lower
    # half encodes the original wood/paint and must remain byte-equivalent.
    mat,=tree["materials"]
    pbr=mat["pbrMetallicRoughness"]
    slot=pbr["metallicRoughnessTexture"]
    if slot["texCoord"]!=1:raise ValueError("Check MR chart")
    pos=tree["images"][tree["textures"][slot["index"]]["source"]]["bufferView"]
    buf=BytesIO()
    material=material_map()
    a,b=span(tree,pos)
    old=np.asarray(Image.open(BytesIO(data[a:b])))
    if old.shape!=material.shape or not np.array_equal(old[len(old)//2:],material[len(old)//2:]):
        raise ValueError("Changed neutral material")
    Image.fromarray(material).save(buf,format="PNG")
    raw=bytearray()
    for i,view in enumerate(tree["bufferViews"]):
        a,b=span(tree,i)
        part=buf.getvalue() if i==pos else data[a:b]
        view.update(byteOffset=len(raw),byteLength=len(part))
        raw.extend(part)
        raw.extend(bytes((-len(raw))%4))
    return raw


def finish(file,out,rig):
    old,data=read_glb(file)
    tree=deepcopy(old)
    raw=bytearray(data)
    mat,=tree["materials"]
    pbr=mat["pbrMetallicRoughness"]
    if "metallicRoughnessTexture" in pbr:
        if rig.name!="chariot_archer":raise ValueError("Check MR material")
        save_glb(tree,polish(tree,data),out)
        return
    if pbr.get("metallicFactor")!=0 or pbr["roughnessFactor"]!=.9:raise ValueError("Nonstandard response")
    sk=Skin.load(rig/"skin.npz")
    scale=float(np.load(rig/"correction.npz")["scale"])
    parts=[]
    count=0
    for m in tree["meshes"]:
        p,=m["primitives"]
        pts=accessor(tree,raw,p["attributes"]["POSITION"])@TO_GLTF/scale
        wheel=m["name"] in ("Wheel.R rim","Wheel.L rim")
        if wheel:
            pts-=sk.joints[sk.names.index(m["name"].split()[0])]
            count+=1
        parts.append((p,chart(pts,wheel)))
    if count!=2:raise ValueError("Expected a wheel pair")
    shared_finish(tree,raw,parts,False,False)
    save_glb(tree,raw,out)
    result,binary=read_glb(out)
    for i in range(len(old["accessors"])):
        if not np.array_equal(accessor(old,data,i),accessor(result,binary,i)):raise ValueError("Geometry changed")


def build(model,out):
    info=checked(model,"actors.json")
    rig=output_folder(info["rig"],model.name)
    stage=Stage(rig,model)
    out.mkdir(exist_ok=False,parents=True)
    objects=deepcopy(info["objects"])
    paths={key:out/(key+".glb") for key in stage.names}
    for key,path in paths.items():
        if key=="chariot":finish(model/path.name,path,rig)
        else:
            copyfile(model/path.name,path)
            if sha(path)!=objects[key]["file"]:raise ValueError("Modified "+key)
        validate_export(out,key)
        objects[key]["file"]=sha(path)
    scene=combine(paths,out/"assembly.glb",stage.plate)
    if scene!=info["scene"]:raise ValueError("Check assembly")
    validate_export(out,"assembly")
    save(out/"split.json",dict(objects=objects,scene=scene))
    run_blender("refine_actor_blender.py",rig,out,stage.seq.unit.ms)
    check=read(out/"split.motion.json")
    print(check,flush=True)
    error=float(np.abs(np.load(out/"blender.npy")-stage.positions).max())
    if error>.0003:raise ValueError("Changed motion")
    save(out/"actors.json",dict(info,physical=sha(model/"actors.json"),objects=objects,
         checks=check,pose_error=error,files={p.name:sha(p) for p in out.iterdir()}))
    result=Stage(rig,out)
    if not np.array_equal(result.occupied,stage.occupied) or not np.array_equal(result.atlas,stage.atlas):
        raise ValueError("Replaced base colour")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("dest")
    parser.add_argument("name")
    args=parser.parse_args()
    throttle(2)
    build(output_folder(args.model,args.name),output_folder(args.dest,args.name))