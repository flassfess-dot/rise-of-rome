"""Preserve the other two actors, the skin and the material layout. Update one actor."""
import argparse
from copy import deepcopy
from shutil import copyfile

import numpy as np
import trimesh

from night_worker import save,sha
from refine_action_bundle import checked
from refine_actor_glb import atlas,combine
from refine_actor_stage import Stage
from refine_cart_views import Kernels,light
from refine_color import projected_samples
from refine_correct_glb import append_array
from refine_phase_colour import estimate,balance
from refine_silhouette_export import run_blender,validate_export,colour_mask
from refine_silhouette_fit import read
from refine_source import output_folder
from refine_tail_glb import put
from rig_gltf import read_glb,save_glb,accessor,TO_GLTF


def appearance(stage,pack):
    ids,tri,uv,image=stage.actors[stage.names[2]]
    # Occlusion by the other actors is required. Do not assign their UVs to the person.
    coords=np.full(stage.uv.shape,-1.,np.float32)
    if not np.array_equal(stage.ids[-len(ids):],ids):raise ValueError("Check draw order")
    coords[-len(ids):]=uv
    seq=stage.seq
    pts=pack["points"][:,stage.ids]*seq.orbit.meters_per_pixel
    rays,_,links=projected_samples(seq,30,pts,stage.tri[7],coords,image,45,80000000,temporal=True)
    k=Kernels()
    before=estimate(k,rays,links,image)
    allow=colour_mask(len(image),uv,tri,pack["base"][ids,2]>104.)
    fit=image
    for _ in range(2):fit=balance(k,rays,links,fit,fit,allow,.14,56,74)
    new=image.copy()
    delta=fit[allow].astype(float)-image[allow]
    y=delta.mean(1,keepdims=True)
    rgb=np.clip(y,-95,95)+np.clip(delta-y,-30,30)
    new[allow]=np.clip(np.rint(image[allow]+rgb),0,255)
    after=estimate(k,rays,links,new)
    print("driver texture",len(rays),before,after,flush=True)
    if after[0]>=before[0]:raise ValueError("Check driver texture")
    return new,dict(rays=len(rays),before=before,after=after,changed=int(np.any(new!=image,axis=2).sum()))


def limited_colour(before,fit,locations):
    """Update base colour without painting the shafts or chariot onto the coat."""
    x,y,z=locations.T
    original=before.astype(float)
    change=fit.astype(float)-original
    blue=original[:,2]>original[:,0]+21.
    # Near the poles and in the space under the front rail the visible
    # surface may be a sliver of the harness covered by the other actors.
    pole=(abs(z+.39*y-70.)<12.)&(abs(x)>13.)&(y<-12.)
    protected=(y>-21.)&(z>40.)
    legs=z<68.
    low=legs|(y>-76.)
    weight=np.where(pole,.16,np.where(low,.72,.95))
    weight[protected]=0.
    neutral=change.mean(1)
    tint=change-neutral[:,None]
    neutral=np.where(legs,np.clip(neutral,-25.,14.),np.clip(neutral,-72.,78.))
    neutral[blue]=np.clip(neutral[blue],-30.,31.)
    width=np.where(legs,7.,np.where(low,12.,22.))[:,None]
    value=original+(neutral[:,None]+np.clip(tint,-width,width))*weight[:,None]
    return np.clip(np.rint(value),0,255).astype(np.uint8)


def restore_coat(before,fit,locations):
    x,y,z=locations.T
    original=before.astype(float)
    change=fit.astype(float)-original
    blue=original[:,2]>original[:,0]+21.
    pole=(abs(z+.39*y-70.)<11.)&(abs(x)>13.)&(y<-12.)
    protected=(y>-21.)&(z>40.)
    legs=z<68.
    low=legs|(y>-76.)
    weight=np.where(pole,.66,1.)
    weight[protected]=.25
    neutral=change.mean(1)
    tint=change-neutral[:,None]
    neutral=np.where(legs,np.clip(neutral,-39.,27.),np.clip(neutral,-105.,121.))
    neutral[blue]=np.clip(neutral[blue],-60.,65.)
    width=np.where(legs,12.,np.where(low,22.,38.))[:,None]*2
    value=original+(neutral[:,None]+np.clip(tint,-width,width))*weight[:,None]
    return np.clip(np.rint(value),0,255).astype(np.uint8)


def equine(stage,pack,restore=False):
    from refine_actor_cloth import mapped
    ids,tri,uv,image=stage.actors["horse"]
    coords=np.full(stage.uv.shape,-1.,np.float32)
    if not np.array_equal(stage.ids[:len(ids)],ids):raise ValueError("Check draw order")
    coords[:len(ids)]=uv
    seq=stage.seq
    pts=pack["points"][:,stage.ids]*seq.orbit.meters_per_pixel
    rays,_,links=projected_samples(seq,30,pts,stage.tri[7],coords,image,45,80000000,temporal=True)
    k=Kernels()
    before=estimate(k,rays,links,image)
    print("visible horse",len(rays),before,flush=True)
    hit,loc,_=mapped(pack["points"][0,ids],np.ascontiguousarray(tri,np.int32),
                     np.ascontiguousarray(uv,np.float32),len(image))
    allow=np.zeros(image.shape[:2],bool)
    allow[hit]=True
    new=image.copy()
    if restore:
        fit=image
        for _ in range(2):fit=balance(k,rays,links,fit,fit,allow,.075,58,85)
        new[hit]=restore_coat(image[hit],fit[hit],loc)
    else:
        fit=balance(k,rays,links,image,image,allow,.18,66,74)
        new[hit]=limited_colour(image[hit],fit[hit],loc)
    after=estimate(k,rays,links,new)
    print("horse texture",after,flush=True)
    if after[0]>=before[0]:raise ValueError("Check horse texture")
    return new,dict(rays=len(rays),before=before,after=after,changed=int(np.any(new!=image,axis=2).sum()))


def team_changes(tree,raw,pack,ids,tri):
    """One primitive per horse. Keep layout, weights, shared time and sealed UV seams."""
    scale=float(pack["scale"])
    changes={}
    start=first=0
    channels=[c for c in tree["animations"][0]["channels"] if c["target"]["path"]=="weights"]
    if len(channels)!=len(tree["meshes"]):raise ValueError("Missing morph animation")
    for ch in channels:
        sampler=tree["animations"][0]["samplers"][ch["sampler"]]
        w=accessor(tree,raw,sampler["output"]).reshape(len(pack["weights"])+1,-1)
        if not np.allclose(w,np.vstack([pack["weights"],pack["weights"][0]]),rtol=0.,atol=1.e-7):
            raise ValueError("Changed controls")
    for m in tree["meshes"]:
        p,=m["primitives"]
        attr=p["attributes"]
        xyz=accessor(tree,raw,attr["POSITION"])@TO_GLTF
        normal=accessor(tree,raw,attr["NORMAL"])
        chosen=ids[start:start+len(xyz)]
        f=accessor(tree,raw,p["indices"]).reshape(-1,3)
        if (len(chosen)!=len(xyz) or np.max(abs(xyz-pack["base"][chosen]*scale))>.00001
                or not np.array_equal(tri[first:first+len(f)],f.astype(int)+start)):
            raise ValueError("Check horse layout")
        unique,index=np.unique(chosen,return_inverse=True)
        for t,q in zip(p["targets"],pack["shape"],strict=True):
            mesh=trimesh.Trimesh(pack["base"][unique]+q[unique],index[f],process=False)
            changes[t["POSITION"]]=q[chosen]@TO_GLTF.T*scale
            changes[t["NORMAL"]]=mesh.vertex_normals[index]@TO_GLTF.T-normal
        first+=len(f)
        start+=len(xyz)
    if first!=len(tri) or start!=len(ids):raise ValueError("Incomplete horse")
    return changes


def person_changes(tree,binary,pack,ids,tri):
    raw=bytes(binary)
    clip,=tree["animations"]
    mesh,=tree["meshes"]
    part,=mesh["primitives"]
    ch,=[c for c in clip["channels"] if c["target"]["path"]=="weights"]
    stream=clip["samplers"][ch["sampler"]]
    w=pack["weights"]
    scale=float(pack["scale"])
    if (len(accessor(tree,raw,stream["input"]))!=len(w)+1 or
            not np.array_equal(accessor(tree,raw,part["indices"]).reshape(-1,3),tri) or
            np.max(abs(accessor(tree,raw,part["attributes"]["POSITION"])@TO_GLTF-pack["base"][ids]*scale))>.00001):
        raise ValueError("Unexpected driver geometry")
    changes={stream["output"]:np.vstack([w,w[0]]).reshape(-1,1)}
    unique,index=np.unique(ids,return_inverse=True)
    v=pack["base"][unique]
    faces=index[tri]
    normal=accessor(tree,raw,part["attributes"]["NORMAL"])
    while len(part["targets"])<w.shape[1]:
        part["targets"].append({k:append_array(tree,binary,np.zeros((1,3)),"VEC3") for k in ("POSITION","NORMAL")})
    mesh["weights"]=[0.]*w.shape[1]
    mesh["extras"]["targetNames"]=[f"Gait.{i:02}" for i in range(w.shape[1])]
    for slot,q in zip(part["targets"],pack["shape"],strict=True):
        pose=trimesh.Trimesh(v+q[unique],faces,process=False)
        changes[slot["POSITION"]]=q[ids]@TO_GLTF.T*scale
        changes[slot["NORMAL"]]=pose.vertex_normals[index]@TO_GLTF.T-normal
    return changes


def transfer(src,dest,pack,ids,tri,texture,horse=False):
    tree,raw=read_glb(src)
    original=deepcopy(tree)
    binary=bytearray(raw)
    changes=(team_changes if horse else person_changes)(tree,binary,pack,ids,tri)
    binary=put(tree,binary,changes)
    binary,_=atlas(tree,binary,texture)
    save_glb(tree,binary,dest)
    tree,binary=read_glb(dest)
    for i in range(len(original["accessors"])):
        if i not in changes and not np.array_equal(accessor(tree,binary,i),accessor(original,raw,i)):
            raise ValueError("Changed protected stream")
    if tree["skins"]!=original["skins"] or tree["nodes"]!=original["nodes"]:
        raise ValueError("Changed skeleton")


def build(rig,actors,dest,restore=False):
    rec=checked(rig,"result.json")
    old=checked(actors,"actors.json")
    src=output_folder(rec["parent"],rig.name)
    if rec["source"]!=sha(src/"result.json") or rec["source"]!=old["source"]:
        raise ValueError("Check original assembly")
    stage=Stage(src,actors)
    with np.load(rig/"correction.npz") as p:pack=dict(p)
    horse=rec.get("horse",False)
    selected="horse" if horse else stage.names[2]
    if restore and not horse:raise ValueError('Coat option requires a horse')
    image,audit=equine(stage,pack,restore) if horse else appearance(stage,pack)
    dest.mkdir(exist_ok=False,parents=True)
    paths={key:dest/(key+".glb") for key in stage.names}
    objects=deepcopy(old["objects"])
    for key,path in paths.items():
        if key==selected:
            ids,tri,_,_=stage.actors[key]
            transfer(actors/path.name,path,pack,ids,tri,image,horse)
        else:
            copyfile(actors/path.name,path)
            if sha(path)!=objects[key]["file"]:raise ValueError("Changed "+key)
        validate_export(dest,key)
        objects[key]["file"]=sha(path)
    scene=combine(paths,dest/"assembly.glb",stage.plate)
    if scene!=old["scene"]:raise ValueError("Assembly changed")
    validate_export(dest,"assembly")
    save(dest/"split.json",dict(objects=objects,scene=scene))
    run_blender("refine_actor_blender.py",rig,dest,stage.seq.unit.ms)
    check=read(dest/"split.motion.json")
    tag=np.load(rig/"standing.npz")["roles"]
    if horse:
        fixed=~np.char.startswith(tag,"Horse")|(stage.positions[:,:,2].min(0)<3.99)
    else:fixed=(tag!="Driver")|(pack["base"][:,2]<=104.)
    if np.max(abs(np.load(dest/"blender.npy")[:,fixed]-stage.positions[:,fixed]))>.001:
        raise ValueError("Moved the rest of the assembly")
    print(dest.name,check,flush=True)
    save(dest/"actors.json",dict(source=sha(rig/"result.json"),rig=rig.parent.name,parent=rec["parent"],
         previous=actors.parent.name,original=sha(actors/"actors.json"),colour=audit,objects=objects,
         scene=scene,person=not horse,horse=horse,restore=restore,contact=True,checks=check,files={p.name:sha(p) for p in dest.iterdir()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("rig","actors","dest"):parser.add_argument(arg)
    parser.add_argument("names",nargs="+")
    parser.add_argument("--restore-coat",action="store_true")
    args=parser.parse_args()
    light()
    for unit in args.names:build(*(output_folder(path,unit) for path in (args.rig,args.actors,args.dest)),restore=args.restore_coat)