"""Preserve independent actors, rebuild only the horse with a sewn feather and its own UVs."""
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
from refine_phase_colour import estimate,balance
from refine_rim_fit import read
from refine_silhouette_export import run_blender,validate_export
from refine_silhouette_fit import read as metadata
from refine_source import output_folder
from refine_tail_glb import put,vacant
from rig_gltf import read_glb,save_glb,accessor,TO_GLTF


def layout(actor,roles,faces,prior,rec):
    ids,tri,uv,image=actor
    original=ids[tri]
    f=faces[roles[faces[:,0]]=="Horse"]
    if len(f)!=len(tri)+4:raise ValueError("Check number of horse faces")
    index=np.asarray(rec["removed"])
    # The source file also includes the other actors, with interleaved faces.
    cut=np.cumsum(roles[prior[:,0]]=="Horse")[index]-1
    keep=np.delete(np.arange(len(tri)),cut)
    if not np.array_equal(f[-6:],rec["bridge"]):raise ValueError("Wrong bridge")
    take=np.ones(len(keep),bool)
    if rec["donor"] is not None:take&=~np.isin(f[:-6,0],rec["tip"])
    keep=keep[take]
    hit=np.r_[take,np.zeros(6,bool)]
    if not np.array_equal(f[hit],original[keep]):raise ValueError("Unexpected topology")
    # Keep every existing seam except the remeshed plume tip. A small padded
    # square per new triangle is enough at the native resolution of the sprite.
    patch=f[~hit]
    pitch=12
    cols=int(np.ceil(np.sqrt(len(patch))))
    rows=int(np.ceil(len(patch)/cols))
    w,h=cols*pitch,rows*pitch
    x,y=vacant(uv,tri,len(image),w,h,5)
    grid=np.arange(len(patch))
    starts=np.column_stack([grid%cols,grid//cols])*pitch+[x,y]
    coords=starts[:,None,:]+[[3.,3.],[9.,3.],[3.,9.]]
    src=uv[np.isin(ids,rec["tip"])]
    shade=image[tuple(np.rint(src[:,::-1]*(len(image)-1)).astype(int).T)]
    colour=np.median(shade,axis=0)
    if colour[2]<=colour[0]:raise ValueError("Lost blue plume")
    texture=image.copy()
    texture[y-2:y+h+2,x-2:x+w+2]=colour
    take,old=np.unique(tri[keep],return_inverse=True)
    split=np.r_[ids[take],patch.ravel()]
    new=np.empty(f.shape,dtype=np.int32)
    new[hit]=old.reshape(-1,3)
    new[~hit]=len(take)+np.arange(patch.size).reshape(-1,3)
    uv=np.vstack([uv[take],coords.reshape(-1,2)/(len(image)-1)]).astype(np.float32)
    if not np.array_equal(split[new],f) or len(np.unique(new))!=len(split):raise ValueError("Check UV seams")
    return split,new,uv,texture


def geometry(tree,raw,pack,sk,actor):
    ids,tri,uv,_=actor
    part,=tree["meshes"][0]["primitives"]
    attr=part["attributes"]
    skin,=tree["skins"]
    match=np.full(len(sk.names),-1)
    for i,slot in enumerate(skin["joints"]):
        name=tree["nodes"][slot]["name"].removeprefix("horse.")
        match[sk.names.index(name)]=i
    joint=np.where(sk.weights[ids]>0.,match[sk.ids[ids]],0)
    if joint.min()<0:raise ValueError("Missing horse joint")
    scale=float(pack["scale"])
    unique,idx=np.unique(ids,return_inverse=True)
    m=trimesh.Trimesh(pack["base"][unique],idx[tri],process=False)
    if not m.is_volume:raise ValueError("Invalid closed horse")
    normals=m.vertex_normals[idx]@TO_GLTF.T
    changes={part["indices"]:tri.reshape(-1,1),attr["NORMAL"]:normals,attr["TEXCOORD_0"]:uv,
             attr["JOINTS_0"]:joint,attr["WEIGHTS_0"]:sk.weights[ids],attr["POSITION"]:pack["base"][ids]@TO_GLTF.T*scale}
    if "TEXCOORD_1" in attr:
        mat,=np.unique(accessor(tree,raw,attr["TEXCOORD_1"]),axis=0)
        changes[attr["TEXCOORD_1"]]=np.tile(mat,(len(ids),1))
    for target,q in zip(part["targets"],pack["shape"],strict=True):
        pose=trimesh.Trimesh(pack["base"][unique]+q[unique],idx[tri],process=False)
        changes[target["POSITION"]]=q[ids]@TO_GLTF.T*scale
        changes[target["NORMAL"]]=pose.vertex_normals[idx]@TO_GLTF.T-normals
    return changes


def colour(stage,pack,actor,factor):
    from refine_actor_cloth import mapped
    from refine_passenger_export import restore_coat
    from refine_steed_markings import markings
    ids,tri,uv,image=actor
    old=len(stage.actors["horse"][0])
    whole=np.r_[ids,stage.ids[old:]]
    faces=np.vstack([tri,stage.tri[6]+len(ids)-old])
    coords=np.full((len(whole),2),-1.,np.float32)
    coords[:len(ids)]=uv
    seq=stage.seq
    pts=pack["points"][:,whole]*seq.orbit.meters_per_pixel
    rays,_,links=projected_samples(seq,30,pts,faces,coords,image,45,80000000,temporal=True)
    k=Kernels()
    before=estimate(k,rays,links,image)
    print("visible horse",len(rays),before,flush=True)
    hit,loc,_=mapped(pack["points"][0,ids],tri,uv,len(image))
    allow=np.zeros(image.shape[:2],bool)
    allow[hit]=True
    new=image.copy()
    fit=image
    for _ in range(2):fit=balance(k,rays,links,fit,fit,allow,.072,60,85)
    new[hit]=restore_coat(image[hit],fit[hit],loc)
    head=loc[:,1]<-154.
    pixels=tuple(x[head] for x in hit)
    new[pixels]=fit[pixels]
    clean=estimate(k,rays,links,new)
    print("coat",clean,flush=True)
    stats=None
    if factor:
        if not 0.<factor<=2. or seq.unit.name!="chariot_archer":raise ValueError("Check markings")
        dst,detail,stats=markings(stage.lib,actor,output_folder("haunch_v1215",seq.unit.name),
                                  output_folder("replay_v1038","heavy_cavalry"))
        new[dst]=np.clip(np.rint(new[dst]+factor*detail),0,255)
    after=estimate(k,rays,links,new)
    print("texture",after,flush=True)
    return new,dict(rays=len(rays),before=before,clean=clean,after=after,scale=factor,markings=stats,
                    changed=int(np.any(new!=image,axis=2).sum()))


def transfer(src,dest,pack,sk,actor,texture):
    tree,raw=read_glb(src)
    original=deepcopy(tree)
    changes=geometry(tree,raw,pack,sk,actor)
    binary=put(tree,raw,changes)
    binary,count=atlas(tree,binary,texture)
    save_glb(tree,binary,dest)
    tree,binary=read_glb(dest)
    for i in range(len(original["accessors"])):
        if i not in changes and not np.array_equal(accessor(tree,binary,i),accessor(original,raw,i)):
            raise ValueError("Changed protected stream")
    if tree["skins"]!=original["skins"] or tree["nodes"]!=original["nodes"]:
        raise ValueError("Changed skeleton")
    return count


def reuse(src,rec,actor):
    prior=checked(src,"actors.json")
    if (not prior.get("plume") or rec["refined"]!=prior["source"] or
            rec["source"]!=sha(output_folder(prior["parent"],src.name)/"result.json")):
        raise ValueError("Check prior topology")
    tree,raw=read_glb(src/"horse.glb")
    part,=tree["meshes"][0]["primitives"]
    ids,tri,uv,image=actor
    if (not np.array_equal(accessor(tree,raw,part["indices"]).reshape(-1,3),tri) or
            not np.array_equal(accessor(tree,raw,part["attributes"]["TEXCOORD_0"]),uv)):
        raise ValueError("Changed atlas coordinates")
    from refine_cart_publish import colour_view,span
    from io import BytesIO
    from PIL import Image
    a,b=span(tree,colour_view(tree))
    texture=np.asarray(Image.open(BytesIO(raw[a:b])))
    if texture.shape!=image.shape:raise ValueError("Check atlas dimensions")
    return texture,dict(atlas_source=sha(src/"actors.json"),fit=prior["colour"])


def build(rig,actors,dest,factor,reference=None):
    rec=checked(rig,"result.json")
    old=checked(actors,"actors.json")
    src=output_folder(rec["parent"],rig.name)
    if rec["source"]!=sha(src/"result.json") or rec["source"]!=old["source"]:
        raise ValueError("Check original assembly")
    stage=Stage(src,actors)
    pack,f,tag,sk=read(rig)
    prior=np.load(src/"surface.npz")["f"]
    actor=layout(stage.actors["horse"],tag,f,prior,rec)
    if reference:
        if factor:raise ValueError("Choose either reuse or markings")
        image,audit=reuse(reference,rec,actor)
    else:image,audit=colour(stage,pack,actor,factor)
    dest.mkdir(exist_ok=False,parents=True)
    paths={key:dest/(key+".glb") for key in stage.names}
    objects=deepcopy(old["objects"])
    for key,path in paths.items():
        if key=="horse":
            objects[key]["texels"]=transfer(actors/path.name,path,pack,sk,actor,image)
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
    check=metadata(dest/"split.motion.json")
    fixed=(tag!="Horse")|(stage.positions[0,:,1]>-145.)
    delta=np.linalg.norm(np.load(dest/"blender.npy")-stage.positions,axis=2)
    if delta[:,fixed].max()>.001:raise ValueError("Motion outside the head")
    print(dest.name,check,"protected",float(delta[:,fixed].max()),flush=True)
    save(dest/"actors.json",dict(source=sha(rig/"result.json"),rig=rig.parent.name,parent=rec["parent"],
         previous=actors.parent.name,original=sha(actors/"actors.json"),colour=audit,objects=objects,
         scene=scene,person=False,horse=True,plume=True,contact=True,checks=check,
         protected=float(delta[:,fixed].max()),files={p.name:sha(p) for p in dest.iterdir()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("rig","actors","dest"):parser.add_argument(arg)
    parser.add_argument("unit",choices=["chariot","chariot_archer"])
    parser.add_argument("--reuse")
    parser.add_argument("--markings",type=float,default=0.)
    args=parser.parse_args()
    light()
    build(*(output_folder(path,args.unit) for path in (args.rig,args.actors,args.dest)),args.markings,
          output_folder(args.reuse,args.unit) if args.reuse else None)