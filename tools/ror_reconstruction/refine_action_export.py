"""Export just the recovered rigid assembly, with separate nodes and one common animated pivot."""
import argparse
from io import BytesIO

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from audit_export import validate
from night_worker import save,sha,throttle,VALIDATOR
from refine_action_fusion import read
from refine_action_track import ACTIONS,ROTATION_SCALE
from refine_cart_publish import pixels
from refine_source import output_folder
from refine_woodwork import CARTS
from rig_gltf import read_glb,save_glb,accessor,TO_GLTF

PARTS={"Wooden frame","Wooden floor","Painted box","Handrail","Trim","Supports"}
NAMES=dict(walk="Walk",idle="Idle",attack="Attack",death="Fall_start")


def transforms(pose,pivot,scale):
    rotation=Rotation.from_rotvec(pose[:,3:]/ROTATION_SCALE).as_matrix()
    translation=pivot+pose[:,:3]-np.einsum("ijk,k->ij",rotation,pivot)
    quat=Rotation.from_matrix(TO_GLTF@rotation@TO_GLTF.T).as_quat()
    for i in range(1,len(quat)):
        if quat[i]@quat[i-1]<0:quat[i]*=-1
    return (translation*scale)@TO_GLTF.T,quat


def curves(rows,action,ms,pivot,scale):
    count=len(rows)
    poses=np.vstack([rows,rows[0 if action in ("idle","walk") else -1]])
    return (np.arange(count+1)[:,None]*ms*.001,*transforms(poses,pivot,scale))


def create(original,atlas,tracks,meta,folder):
    source,buf=read_glb(original)
    tree=dict(scene=0,scenes=[dict(nodes=[0])],asset=dict(version="2.0",generator="RoR rigid clip study"),
              nodes=[dict(name="Carriage",children=[])],meshes=[],animations=[],bufferViews=[],accessors=[],
              textures=[dict(source=0)],materials=[dict(name="Paint and timber",pbrMetallicRoughness=dict(
                  metallicFactor=0.,roughnessFactor=1.,baseColorTexture=dict(index=0)))])
    binary=bytearray()
    def view(blob):
        index=len(tree["bufferViews"])
        tree["bufferViews"].append(dict(buffer=0,byteOffset=len(binary),byteLength=len(blob)))
        binary.extend(blob)
        binary.extend(bytes((-len(blob))%4))
        return index
    def add(data,format,indices=False,bounds=False,attribute=False):
        a=np.ascontiguousarray(data,"<u4" if indices else "<f4")
        item=dict(bufferView=view(a.tobytes()),componentType=5125 if indices else 5126,type=format,count=len(a))
        if attribute or indices:
            tree["bufferViews"][item["bufferView"]]["target"]=34963 if indices else 34962
        if bounds:item.update(min=a.min(0).tolist(),max=a.max(0).tolist())
        tree["accessors"].append(item)
        return len(tree["accessors"])-1
    image=BytesIO()
    Image.fromarray(atlas).save(image,format="PNG")
    tree["images"]=[dict(mimeType="image/png",bufferView=view(image.getvalue()))]
    for part in source["meshes"]:
        title=part["name"]
        if title not in PARTS:continue
        primitive,=part["primitives"]
        attr=primitive["attributes"]
        keep={}
        for tag,kind in [("POSITION","VEC3"),("NORMAL","VEC3"),("TEXCOORD_0","VEC2")]:
            keep[tag]=add(accessor(source,buf,attr[tag]),kind,bounds=tag=="POSITION",attribute=True)
        indices=add(accessor(source,buf,primitive["indices"]),"SCALAR",True)
        tree["nodes"][0]["children"].append(len(tree["nodes"]))
        tree["nodes"].append(dict(name=title,mesh=len(tree["meshes"])))
        tree["meshes"].append(dict(name=title,primitives=[dict(material=0,attributes=keep,indices=indices)]))
    if len(tree["meshes"]) not in (3,6):raise ValueError("Check body partition")
    for key in ACTIONS:
        t,translation,rotation=tracks[key]
        times=add(t,"SCALAR",bounds=True)
        clip=dict(name=NAMES[key],samplers=[],channels=[],extras=meta[key])
        for i,(tag,data,kind) in enumerate([("translation",translation,"VEC3"),("rotation",rotation,"VEC4")]):
            clip["samplers"].append(dict(input=times,output=add(data,kind),interpolation="LINEAR"))
            clip["channels"].append(dict(sampler=i,target=dict(node=0,path=tag)))
        tree["animations"].append(clip)
    path=folder/"body.glb"
    if path.exists():raise FileExistsError(path)
    save_glb(tree,binary,path)
    issues=validate(path,VALIDATOR,folder/"body.validation.json")
    if issues["numWarnings"] or issues["numErrors"]:raise ValueError("Invalid body motion")
    loaded,raw=read_glb(path)
    if not np.array_equal(pixels(loaded,raw),atlas):raise ValueError("Wrong atlas")
    for new in loaded["meshes"]:
        old,=[m for m in source["meshes"] if m["name"]==new["name"]]
        a,b=[part["primitives"][0] for part in (old,new)]
        for field in ("POSITION","NORMAL","TEXCOORD_0","indices"):
            u,v=[p["indices"] if field=="indices" else p["attributes"][field] for p in (a,b)]
            if not np.array_equal(accessor(source,buf,u),accessor(loaded,raw,v)):
                raise ValueError("Different source geometry")
    return [m["name"] for m in loaded["meshes"]]


def load_body(folder):
    tree,buf=read_glb(folder/"body.glb")
    tracks={}
    for ani in tree["animations"]:
        a,b=ani["samplers"]
        if a["input"]!=b["input"]:raise ValueError("Asynchronous tracks")
        times=accessor(tree,buf,a["input"]).ravel()
        t=accessor(tree,buf,a["output"])@TO_GLTF
        r=Rotation.from_quat(accessor(tree,buf,b["output"])).as_matrix()
        tracks[ani["name"]]=(times,t,TO_GLTF.T@r@TO_GLTF)
    xyz=[]
    uv=[]
    faces=[]
    off=0
    for m in tree["meshes"]:
        p=m["primitives"][0]
        a=p["attributes"]
        xyz.append(accessor(tree,buf,a["POSITION"])@TO_GLTF)
        uv.append(accessor(tree,buf,a["TEXCOORD_0"]))
        faces.append(accessor(tree,buf,p["indices"]).reshape(-1,3).astype(np.int32)+off)
        off+=len(xyz[-1])
    return np.vstack(xyz),np.vstack(faces),np.vstack(uv),pixels(tree,buf),tracks


def export(edition,name,output):
    import shutil
    folder=output_folder(edition,name)
    fusion=read(folder/"fusion.json")
    sources=read(folder/"sources.json")
    raw=read(folder/"registration.json")["actions"]
    ref=output_folder(sources["edition"],name)
    src=ref/"cart.glb"
    if (sha(src)!=fusion["split"] or sha(folder/"texture.npz")!=fusion["file"] or
            sha(folder/"registration.json")!=fusion["registration"] or
            read(folder/"registration.json")["sources"]!=sha(folder/"sources.json") or
            sources["cameras"]!=sha(folder/"cameras.npz")):
        raise ValueError("Changed inputs")
    with np.load(folder/"cameras.npz") as geom:
        scale=float(geom["scale"])
        pivot=geom["pivot"]
    with np.load(folder/"texture.npz") as tex:
        atlas=pixels(*read_glb(src))
        start=int(tex["start"])
        atlas[start:,start:]=tex["result"]
    center=np.asarray(raw["walk"]["rows"])[:,:6].mean(0)
    tracks={}
    meta={}
    for key,action in raw.items():
        sheet=sources["files"][key]["sheet"]
        count=action["accepted"]
        pose=np.asarray(action["rows"])[:count,:6]-center
        meta[key]=dict(source=sheet["file"],frames=count,period_ms=sheet["ms"],
                       partial=count!=sheet["frames"],loop=key in ("walk","idle"))
        tracks[key]=curves(pose,key,sheet["ms"],pivot,scale)
    dest=output_folder(output,name)
    dest.mkdir(parents=True,exist_ok=False)
    for file in ("sources.json","registration.json","fusion.json","coverage.json"):
        shutil.copyfile(folder/file,dest/file)
    folder=dest
    parts=create(src,atlas,tracks,meta,folder)
    xyz,f,uv,_,replay=load_body(folder)
    path=output_folder(read(ref/"colour.json")["rig"],name)
    with np.load(path/"correction.npz") as a,np.load(path/"standing.npz") as b:
        match=cKDTree(a["base"]*scale)
        dist,order=match.query(xyz)
        from refine_cart_palette import PARTS as original
        if dist.max()>.00001 or not np.array_equal(np.unique(order),np.flatnonzero(np.isin(b["roles"],original))):
            raise ValueError("Check rigid selection")
        rest=np.max(abs(xyz/scale-a["points"][0,order]))
        if rest>.001:raise ValueError("Rest shape is not the reference")
    err=0.
    for key in ACTIONS:
        t,offset,rotation=replay[NAMES[key]]
        if not np.allclose(t,tracks[key][0].ravel(),atol=1.e-6):raise ValueError("Timing error")
        for i,p in enumerate(np.array(raw[key]["rows"])[:len(t)-1,:6]-center):
            q=(xyz/scale-pivot)@Rotation.from_rotvec(p[3:]/ROTATION_SCALE).as_matrix().T+pivot+p[:3]
            got=(xyz@rotation[i].T+offset[i])/scale
            err=max(err,float(np.max(abs(q-got))))
        j=0 if meta[key]["loop"] else -2
        if not (np.allclose(rotation[-1],rotation[j]) and np.allclose(offset[-1],offset[j])):
            raise ValueError("Wrong end of action")
    if err>.001:raise ValueError("Playback error")
    record=dict(name=name,input=edition,motion=meta,parts=parts,faces=len(f),vertices=len(xyz),error=err,
                rest=float(rest),scale=scale,source=fusion["split"],
                files={f:sha(folder/f) for f in ("body.glb","body.validation.json","fusion.json",
                                                 "registration.json","sources.json","coverage.json")})
    save(folder/"body.json",record)
    print(name,parts,err,rest,flush=True)


def verify_import(edition,names):
    import subprocess
    from pathlib import Path
    from night_worker import BLENDER
    folders=[]
    for name in names:
        folder=output_folder(edition,name)
        test={}
        for key,(t,pos,r) in load_body(folder)[-1].items():
            mat=np.tile(np.eye(4),(len(t),1,1))
            mat[:,:3,3]=pos
            mat[:,:3,:3]=r
            test[key+"_pose"]=mat
            test[key+"_t"]=t
        np.savez(folder/"sample.npz",**test)
        folders.append(str(folder))
    run=Path(__file__).with_name("refine_action_blender.py")
    subprocess.run([str(BLENDER),"--background","--factory-startup","--threads","1",
                    "--python-exit-code","1","--python",str(run),"--",*folders],check=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("edition")
    parser.add_argument("output")
    parser.add_argument("names",nargs="+",choices=tuple(CARTS))
    args=parser.parse_args()
    throttle(1)
    for name in args.names:export(args.edition,name,args.output)
    verify_import(args.output,args.names)