"""Publish separately selectable objects with one checked skeleton and a shared colour atlas."""
from copy import deepcopy
import json

import numpy as np
from scipy.spatial import cKDTree
import trimesh

from audit_export import validate
from night_worker import save,sha,VALIDATOR
from refine_fit import Skin
from rig_gltf import read_glb,save_glb,read_mesh,accessor


def groups(mesh,rig,inside):
    joint=[rig.names.index(k) for k in ("Wheel.R","Wheel.L")]
    group=np.zeros(len(mesh.vertices),int)
    group[inside]=1
    if not inside.any() or not (mesh.vertices[inside,2].min()<59. and mesh.vertices[inside,2].max()>205.):
        raise ValueError("Incomplete standing figure")
    driver,=[ids for ids in trimesh.graph.connected_components(mesh.edges_unique,nodes=np.arange(len(group)))
             if inside[ids].any()]
    if not np.array_equal(np.sort(driver),np.flatnonzero(inside)):
        raise ValueError("Disconnected driver")
    for i,j in enumerate(joint):
        on=((rig.ids==j)*rig.weights).sum(1)>.9999
        if not on.any() or group[on].any():raise ValueError("Check wheel weights")
        group[on]=2+i
    if np.ptp(group[mesh.faces],axis=1).any():raise ValueError("Shared face across objects")
    return group


def coach_parts(roles,labels):
    required={"Driver","Deck","Frame","Body","Wheel.R","Wheel.L"}
    present=set(labels)
    if not required<=present or not ({"Horse"}<=present or {"Horse.R","Horse.L"}<=present):
        raise ValueError("Incomplete chariot assembly")
    parts=["Frame","Driver","Wheel.R","Wheel.L","Deck","Body"]+sorted(present-required)
    group=np.array([parts.index(t) for t in labels])
    if np.any(roles[group>3]) or not np.array_equal(roles[group<=3],group[group<=3]):
        raise ValueError("Remapping a person or a wheel")
    titles={"Body":"Painted box","Deck":"Wooden floor","Frame":"Wooden frame","Wheel.L":"Wheel.L rim",
            "Wheel.R":"Wheel.R rim","Rail":"Handrail","Trim":"Trim","Upright":"Supports","Brace":"Front stays"}
    return group,[titles.get(k,str(k)) for k in parts]


def reindex(tree,raw,labels,names):
    """Reuse the original accessor numbers for the first piece. Copy no unreferenced binary data."""
    src=deepcopy(tree)
    mesh,=src["meshes"]
    part,=mesh["primitives"]
    root,=[n for n,entry in enumerate(src["nodes"]) if "mesh" in entry]
    scene=tree["scenes"][tree["scene"]]
    if root not in scene["nodes"]:raise ValueError("Expected top-level skinned surface")
    clip,=tree["animations"]
    track,=[ch for ch in clip["channels"] if ch["target"]==dict(node=root,path="weights")]
    f=accessor(src,raw,part["indices"]).reshape(-1,3)
    if (np.ptp(labels[f],axis=1).any() or not np.array_equal(np.unique(labels),np.arange(len(names)))
            or len(labels)!=len(np.unique(f))):
        raise ValueError("Bad detached group indices")
    size=len(tree["bufferViews"])
    patches={}
    binding=[]
    for j,title in enumerate(names):
        select=labels[f[:,0]]==j
        vertices,indices=np.unique(f[select],return_inverse=True)
        dst=deepcopy(mesh)
        p,=dst["primitives"]
        dst["name"]=title
        if not j:
            tree["meshes"][0]=dst
            tree["nodes"][root]["name"]=title
        else:
            node_id=len(tree["nodes"])
            tree["meshes"].append(dst)
            tree["nodes"].append(dict(src["nodes"][root],mesh=j,name=title))
            scene["nodes"].append(node_id)
            channel=deepcopy(track)
            channel["target"]["node"]=node_id
            clip["channels"].append(channel)
        addresses={}
        def pack(i,index=None):
            entry=deepcopy(src["accessors"][i])
            before=accessor(src,raw,i)
            view=deepcopy(src["bufferViews"][entry["bufferView"]])
            if (entry.get("byteOffset",0) or "byteStride" in view or
                    sum(a["bufferView"]==entry["bufferView"] for a in src["accessors"])!=1):
                raise ValueError("Noncontiguous accessor")
            data=before[vertices] if index is None else index.reshape(-1,1).astype(before.dtype)
            if index is not None and not np.array_equal(index.ravel(),data.ravel()):
                raise ValueError("Index overflow")
            entry["count"]=len(data)
            if "min" in entry:entry.update(min=data.min(0).tolist(),max=data.max(0).tolist())
            slot=i
            if j:
                entry["bufferView"]=len(tree["bufferViews"])
                slot=len(tree["accessors"])
                tree["bufferViews"].append(view)
                tree["accessors"].append(entry)
            else:tree["accessors"][i]=entry
            if entry["bufferView"] in patches:raise ValueError("Reused attribute")
            patches[entry["bufferView"]]=data.tobytes()
            addresses[i]=slot
            return slot
        p["indices"]=pack(part["indices"],indices)
        for group in [p["attributes"],*p["targets"]]:
            for key,slot in group.items():group[key]=pack(slot)
        binding.append((vertices,select,addresses))
    binary=bytearray()
    for i,view in enumerate(tree["bufferViews"]):
        if i in patches:data=patches[i]
        else:
            if i>=size:raise ValueError("New view without data")
            pos=view.get("byteOffset",0)
            data=raw[pos:pos+view["byteLength"]]
        view.update(byteOffset=len(binary),byteLength=len(data))
        binary.extend(data)
        binary.extend(bytes((-len(binary))%4))
    return binary,binding


def publish(src,dest):
    dest.mkdir(parents=True,exist_ok=False)
    path=src/"walk.glb"
    with np.load(src/"correction.npz") as pack:
        v=pack["base"]
        scale=float(pack["scale"])
    f=np.load(src/"surface.npz")["f"]
    rig=Skin.load(src/"skin.npz")
    inside=np.load(src/"standing.npz")["inside"]
    roles=groups(trimesh.Trimesh(v,f,process=False),rig,inside)
    points=read_mesh(path)[0]/scale
    error,weld=cKDTree(v).query(points)
    if error.max()>.0004 or len(np.unique(weld))!=len(v):raise ValueError("Ambiguous weld")
    names=["Chariot and horse","Driver","Wheel.R rim","Wheel.L rim"]
    with np.load(src/"standing.npz") as pack:
        if "roles" in pack:roles,names=coach_parts(roles,pack["roles"])
    tree,data=read_glb(path)
    original=deepcopy(tree)
    binary,table=reindex(tree,data,roles[weld],names)
    target=dest/"assembly.glb"
    save_glb(tree,binary,target)
    checks=validate(target,VALIDATOR,dest/"validation.json")
    if checks["numErrors"] or checks["numWarnings"]:raise ValueError("Invalid glTF")
    tree,raw=read_glb(target)
    prim=original["meshes"][0]["primitives"][0]
    faces=accessor(original,data,prim["indices"]).reshape(-1,3)
    rows=[]
    for j,(verts,select,addresses) in enumerate(table):
        for before,after in addresses.items():
            a=accessor(original,data,before)
            b=accessor(tree,raw,after)
            if before==prim["indices"]:
                if not np.array_equal(faces[select],verts[b.reshape(-1,3)]):raise ValueError("Incorrect face order")
            elif not np.array_equal(a[verts],b):raise ValueError("Different vertex data")
        rows.append(dict(name=names[j],faces=int(select.sum()),vertices=len(verts)))
    for i in range(len(original["accessors"])):
        if i not in table[0][2] and not np.array_equal(accessor(original,data,i),accessor(tree,raw,i)):
            raise ValueError("Different animation")
    def images(tree,buf):
        result=[]
        for img in tree["images"]:
            view=tree["bufferViews"][img["bufferView"]]
            start=view.get("byteOffset",0)
            result.append(buf[start:start+view["byteLength"]])
        return result
    if (images(tree,raw)!=images(original,data)
            or any(tree.get(k)!=original.get(k) for k in ["materials","textures","samplers"])):
        raise ValueError("Changed material or atlas")
    save(dest/"parts.json",dict(source=sha(path),output=sha(target),parts=rows,scale=scale))
    np.savez(dest/"groups.npz",group=roles,weld=weld)
    print(rows,flush=True)


def run(case,version,compare=None):
    import subprocess
    from night_worker import BLENDER,throttle,HERE
    from refine_cabin_review import draw
    from refine_source import discover,ASSETS,output_folder
    from refine_suite import verified
    parent,name=case.split("/")
    if name not in ("chariot_archer","chariot","scythed_chariot"):raise ValueError("Check unit")
    throttle(1)
    src=output_folder(parent,name)
    dest=output_folder(version,name)
    if not verified(src):raise ValueError("Invalid source")
    meta=json.loads((src/"corrective.json").read_bytes())
    original=output_folder(meta["parent"]["version"],name)
    if (not verified(original) or sha(original/"walk.glb")!=meta["parent"]["hash"]
            or meta["standing"]["output"]!=sha(src/"walk.glb")
            or meta["standing"]["remap"]!=sha(src/"standing.npz")):
        raise ValueError("Check source tracks and partition")
    publish(src,dest)
    unit=discover(ASSETS)[name]
    subprocess.run([str(BLENDER),"--background","--factory-startup","--threads","1",
                    "--python-exit-code","1","--python",str(HERE/"refine_assembly_blender.py"),"--",
                    str(src),str(dest),str(unit.ms)],check=True)
    if compare is not None:
        original=output_folder(compare,name)
        if not verified(original):raise ValueError("Invalid comparison")
    draw(src,original,dest)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("case")
    parser.add_argument("--version",required=True)
    parser.add_argument("--compare",help="Earlier checked rig to show in the centre of the video")
    run(**vars(parser.parse_args()))