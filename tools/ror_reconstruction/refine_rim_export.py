"""Update the wheels or wooden structure and its atlas footprint, then reassemble from standalone imports."""
import argparse
from copy import deepcopy
from shutil import copyfile

import numpy as np
from scipy.spatial import cKDTree
import trimesh

from night_worker import save,sha
from refine_action_bundle import checked
from refine_actor_glb import atlas,combine
from refine_actor_stage import Stage
from refine_cart_views import Kernels,light
from refine_color import projected_samples
from refine_phase_colour import estimate,balance
from refine_silhouette_export import run_blender,validate_export,colour_mask
from refine_silhouette_fit import read
from refine_source import output_folder
from refine_tail_glb import put
from rig_gltf import read_glb,save_glb,accessor,TO_GLTF


def tint(stage,mask,points,wood=False,tag=None,base=None):
    ids,tri,uv,image=stage.actors["chariot"]
    plate=stage.plate
    archer=stage.seq.unit.name=="chariot_archer"
    if wood and not archer:mask=np.isin(tag,tag[ids])
    allow=colour_mask(len(image),uv,tri,mask[ids])
    # Other actors occlude the cart even where it has no texture coordinates.
    coords=np.full(stage.uv.shape,-1.,np.float32)
    cart=slice(len(stage.actors["horse"][0]),len(stage.actors["horse"][0])+len(ids))
    if not np.array_equal(stage.ids[cart],ids):raise ValueError("Check draw order")
    coords[cart]=np.where(mask[ids,None],uv,-1.)
    seq=stage.seq
    pts=points[:,stage.ids]*seq.orbit.meters_per_pixel
    rays,_,links=projected_samples(seq,30,pts,stage.tri[7],coords,plate,45,80000000,temporal=True)
    k=Kernels()
    before=estimate(k,rays,links,plate)
    if wood:
        from refine_wood_colour import restore
        standalone,new=restore(k,rays,links,plate,image,allow,ids,tri,uv,tag,base,archer)
    else:
        fit=balance(k,rays,links,plate,plate,allow,.14,48,54)
        # Keep the metal colour without imprinting the blanket onto the iron.
        new=plate.copy()
        delta=fit[allow].astype(float)-plate[allow]
        y=delta.mean(1,keepdims=True)
        patch=np.clip(np.rint(y+np.clip(delta-y,-9,9)),-54,54)
        new[allow]=np.clip(plate[allow]+patch,0,255)
        standalone=image.copy()
        standalone[allow]=new[allow]
    after=estimate(k,rays,links,new)
    print("cart texture",len(rays),before,after,flush=True)
    if after[0]>=before[0]:raise ValueError("Check cart texture")
    return standalone,new,dict(rays=len(rays),before=before,after=after,changed=int(np.any(new!=plate,axis=2).sum()))


def normals(tree,raw,p,ids,mesh,scale):
    """Weld UV seams for normals, keeping the original GLB's control count and offsets."""
    unique,index,inverse=np.unique(ids,return_index=True,return_inverse=True)
    faces=inverse[accessor(tree,raw,p["indices"]).reshape(-1,3)]
    result={}
    for target in p["targets"]:
        offset=accessor(tree,raw,target["POSITION"])
        if not np.any(offset):continue
        if not np.array_equal(offset[index[inverse]],offset):raise ValueError("Split shape control")
        moved=mesh.vertices[unique]+(offset[index]@TO_GLTF)/scale
        shape=trimesh.Trimesh(moved,faces,process=False)
        result[target["NORMAL"]]=(shape.vertex_normals[inverse]-mesh.vertex_normals[ids])@TO_GLTF.T
    return result


def update_cart(src,dest,old,mesh,scale,mask,texture,wood):
    tree,raw=read_glb(src)
    original=deepcopy(tree)
    nearest=cKDTree(old*scale)
    edits={}
    done=np.zeros(len(old),bool)
    for m in tree["meshes"]:
        p,=m["primitives"]
        attr=p["attributes"]
        distance,ids=nearest.query(accessor(tree,raw,attr["POSITION"])@TO_GLTF)
        if distance.max()>.00001:raise ValueError("Unexpected surface")
        if not mask[ids].any():continue
        if not mask[ids].all():raise ValueError("Mixed ownership")
        if wood:edits.update(normals(tree,raw,p,ids,mesh,scale))
        else:
            for target in p["targets"]:
                if any(np.abs(accessor(tree,raw,key)).max()>1.e-6 for key in target.values()):
                    raise ValueError("Deformable wheel")
        edits[attr["POSITION"]]=mesh.vertices[ids]@TO_GLTF.T*scale
        edits[attr["NORMAL"]]=mesh.vertex_normals[ids]@TO_GLTF.T
        done[ids]=True
    if not np.array_equal(done,mask):raise ValueError("Incomplete cart")
    updated=put(tree,raw,edits)
    updated,_=atlas(tree,updated,texture)
    save_glb(tree,updated,dest)
    tree,updated=read_glb(dest)
    for i in range(len(original["accessors"])):
        if i not in edits and not np.array_equal(accessor(tree,updated,i),accessor(original,raw,i)):
            raise ValueError("Changed the rest of the carriage")


def build(rig,actors,dest,wood=False):
    rec=checked(rig,"result.json")
    old=checked(actors,"actors.json")
    src=output_folder(rec["parent"],rig.name)
    if rec["source"]!=sha(src/"result.json") or rec["source"]!=old["source"]:
        raise ValueError("Check original assembly")
    stage=Stage(src,actors)
    tag=np.load(rig/"standing.npz")["roles"]
    if wood:
        from refine_wood_fit import EDIT
        mask=np.isin(tag,EDIT)&(tag!="Deck")
    else:mask=np.char.startswith(tag,"Wheel.")
    base=np.load(src/"correction.npz")["base"]
    with np.load(rig/"correction.npz") as p:
        mesh=trimesh.Trimesh(p["base"],np.load(rig/"surface.npz")["f"],process=False)
        if not np.array_equal(mesh.vertices[~mask],base[~mask]):raise ValueError("Changed actors")
        scale=float(p["scale"])
        image,plate,audit=tint(stage,mask,p["points"],wood,tag,base)
    dest.mkdir(exist_ok=False,parents=True)
    paths={key:dest/(key+".glb") for key in stage.names}
    objects=deepcopy(old["objects"])
    for key,path in paths.items():
        if key=="chariot":update_cart(actors/path.name,path,base,mesh,scale,mask,image,wood)
        else:
            copyfile(actors/path.name,path)
            if sha(path)!=objects[key]["file"]:raise ValueError("Changed "+key)
        validate_export(dest,key)
        objects[key]["file"]=sha(path)
    scene=combine(paths,dest/"assembly.glb",plate)
    if scene!=old["scene"]:raise ValueError("Assembly changed")
    validate_export(dest,"assembly")
    save(dest/"split.json",dict(objects=objects,scene=scene))
    run_blender("refine_actor_blender.py",rig,dest,stage.seq.unit.ms)
    check=read(dest/"split.motion.json")
    if np.max(abs(np.load(dest/"blender.npy")[:,~mask]-stage.positions[:,~mask]))>.001:
        raise ValueError("Moved the rest of the assembly")
    print(dest.name,check,flush=True)
    save(dest/"actors.json",dict(source=sha(rig/"result.json"),rig=rig.parent.name,parent=rec["parent"],
         previous=actors.parent.name,original=sha(actors/"actors.json"),colour=audit,objects=objects,
         scene=scene,contact=True,checks=check,files={p.name:sha(p) for p in dest.iterdir()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("rig","actors","dest"):parser.add_argument(arg)
    parser.add_argument("names",nargs="+")
    parser.add_argument("--wood",action="store_true")
    args=parser.parse_args()
    light()
    for unit in args.names:build(*(output_folder(path,unit) for path in (args.rig,args.actors,args.dest)),wood=args.wood)