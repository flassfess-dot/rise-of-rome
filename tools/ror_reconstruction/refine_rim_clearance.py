"""Preserve separation of nearly tangent surfaces through float32 GLB and Blender import."""
import argparse
from copy import deepcopy
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree
import torch
import trimesh

from night_worker import save,sha
from refine_action_bundle import checked
from refine_actor_glb import combine
from refine_actor_stage import Stage
from refine_cart_views import Kernels,gpu,light
from refine_coach_fix import local_adjust
from refine_contact import detect
from refine_pitch_fit import evaluate
from refine_rim_contact import gaps
from refine_rim_fit import read
from refine_silhouette_basis import separating_margin
from refine_silhouette_export import run_blender,validate_export
from refine_silhouette_fit import read as record
from refine_source import ROOT,output_folder
from refine_subframe import affine
from refine_tail_glb import put
from rig_gltf import read_glb,save_glb,accessor,TO_GLTF


def reproduced(k,src,model,ms,f):
    with TemporaryDirectory(dir=ROOT) as folder:
        run_blender("refine_haunch_blender.py",src,model,folder,ms)
        q=np.load(Path(folder)/"samples.npy")
    hits=detect(k,gpu(q),gpu(f,torch.int32)).cpu().numpy()
    if not len(hits):raise ValueError("No defect to repair")
    sample=q[hits[:,0,None,None],f[hits[:,1:]]].astype(float)
    clearance=separating_margin(sample[:,0],sample[:,1])
    bad=hits[clearance<=0].copy()
    if not len(bad):raise ValueError("Already separated")
    bad[:,0]*=8
    return bad,float(clearance.min())


def rewrite(source,path,mesh,scale,tag,old,new,changed):
    original,data=read_glb(source)
    t=deepcopy(original)
    tree=cKDTree(mesh.vertices*scale)
    entries=[]
    updates={}
    active=np.zeros(len(changed),bool)
    for m in t["meshes"]:
        p,=m["primitives"]
        dist,ids=tree.query(accessor(t,data,p["attributes"]["POSITION"])@TO_GLTF)
        if dist.max()>1.e-5 or not np.all(tag[ids]==m["name"]):raise ValueError("Unknown horse")
        if not changed[ids].any():continue
        one_ring=changed.copy()
        one_ring[mesh.faces[changed[mesh.faces].any(1)]]=True
        entries.append((p,ids,one_ring[ids]))
        active[ids]=changed[ids]
    if not np.array_equal(active,changed):raise ValueError("Missing surface")
    for j in np.flatnonzero(np.any(old!=new,axis=(1,2))):
        moved=mesh.copy()
        moved.vertices=mesh.vertices+new[j]
        normals=(moved.vertex_normals-mesh.vertex_normals)@TO_GLTF.T
        for p,ids,local in entries:
            if len(p["targets"])!=len(new):raise ValueError("Wrong knot count")
            pos=p["targets"][j]["POSITION"]
            normal=p["targets"][j]["NORMAL"]
            x=accessor(t,data,pos).copy()
            if np.max(abs(x@TO_GLTF-old[j,ids]*scale))>1.e-6:raise ValueError("Wrong morph")
            use=changed[ids]
            x[use]=new[j,ids[use]]@TO_GLTF.T*scale
            y=accessor(t,data,normal).copy()
            y[local]=normals[ids[local]]
            updates[pos]=x
            updates[normal]=y
    result=put(t,data,updates)
    save_glb(t,result,path)
    t,result=read_glb(path)
    for i in range(len(original["accessors"])):
        if i not in updates and not np.array_equal(accessor(original,data,i),accessor(t,result,i)):
            raise ValueError("Unrelated edits")


def repair(src,model,dest,out):
    info=checked(src,"result.json")
    prev=checked(model,"actors.json")
    stage=Stage(src,model)
    pack,f,tag,sk=read(src)
    m=trimesh.Trimesh(pack["base"],f,process=False)
    ms=stage.seq.unit.ms
    k=Kernels()
    bad,margin=reproduced(k,src,model,ms,f)
    if not np.all(tag[f[bad[:,1:]]]=="Horse.R"):raise ValueError("Different contact")
    _,q=local_adjust(m,sk,pack["shape"],tag=="Horse.R",bad,128,margin=.019,iterations=100)
    change=np.any(q!=pack["shape"],axis=(0,2))
    peak=float(np.linalg.norm(q-pack["shape"],axis=2).max())
    secured=float(np.vstack(list(gaps(m.vertices,f,sk,q,bad))).min())
    print(bad[:,0],margin,peak,secured,flush=True)
    if peak>.06 or secured<.004 or not np.all(tag[change]=="Horse.R"):raise ValueError("Insufficient clearance")
    p=pack["points"].copy()
    p[:,change]=evaluate(affine(sk,1),gpu(m.vertices),gpu(pack["weights"]),gpu(q)).cpu().numpy()[:,change]
    dest.mkdir(exist_ok=False,parents=True)
    for file in ("skin.npz","surface.npz","standing.npz"):copyfile(src/file,dest/file)
    np.savez(dest/"correction.npz",**dict(pack,points=p,shape=q))
    proof=dict(source=sha(src/"result.json"),before=margin,minimum=secured,hits=bad.tolist(),
               changed=np.flatnonzero(change).tolist(),peak=peak)
    info.pop("proof")
    save(dest/"result.json",dict(info,clearance=proof,files={p.name:sha(p) for p in dest.iterdir()}))
    out.mkdir(exist_ok=False,parents=True)
    paths={key:out/(key+".glb") for key in stage.names}
    objects=deepcopy(prev["objects"])
    for key,path in paths.items():
        if key=="horse":rewrite(model/path.name,path,m,float(pack["scale"]),tag,pack["shape"],q,change)
        else:
            copyfile(model/path.name,path)
            if sha(path)!=objects[key]["file"]:raise ValueError("Changed "+key)
        validate_export(out,key)
        objects[key]["file"]=sha(path)
    scene=combine(paths,out/"assembly.glb",stage.plate)
    if scene!=prev["scene"]:raise ValueError("Check assembly")
    validate_export(out,"assembly")
    save(out/"split.json",dict(objects=objects,scene=scene))
    run_blender("refine_actor_blender.py",dest,out,ms)
    check=record(out/"split.motion.json")
    if np.max(abs(np.load(out/"blender.npy")[:,~change]-stage.positions[:,~change]))>.001:
        raise ValueError("Unexpected motion")
    print(check,flush=True)
    save(out/"actors.json",dict(prev,source=sha(dest/"result.json"),rig=dest.parent.name,
         clearance=proof,repair=sha(model/"actors.json"),objects=objects,scene=scene,checks=check,
         files={p.name:sha(p) for p in out.iterdir()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("paths",nargs=4)
    args=parser.parse_args()
    light()
    repair(*(output_folder(path,"scythed_chariot") for path in args.paths))