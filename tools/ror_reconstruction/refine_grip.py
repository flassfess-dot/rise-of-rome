"""Rebind a rigid shell about its grip while retaining the original skin and animation."""
import argparse
from dataclasses import replace
import json
import os
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch

from night_worker import save,sha,throttle
from night_hull import native
from night_review import playback
from refine_contours import Kernels,gpu
from refine_contact import detect
from refine_export import assess
from refine_fit import Skin
from refine_polish import load_surface,validate_parent
from refine_shape import previous
from refine_source import ASSETS,ROOT,PixelCentre,discover,output_folder
from refine_suite import verified
from rig_gltf import TO_GLTF,read_glb,save_glb,accessor


def choose(mesh,skin,n,j,seed=108):
    """Select a near-vertical hanging pose without penetrating the thigh or palm."""
    rng=np.random.default_rng(seed)
    pivot=skin.tips[j]
    palm=((skin.ids[:n]==j)&(skin.weights[:n]>.975)).any(1)
    grip=mesh.vertices[:n][palm]
    if not len(grip):raise ValueError("No hand attached")
    base=mesh.vertices[n:]-pivot
    k=Kernels()
    faces=gpu(mesh.faces,torch.int32)
    best=None
    for _ in range(6):
        num=96
        angles=rng.uniform([-16,-24,-8],[6,-10,8],size=(num,3))
        offsets=rng.uniform([-1,-1,0],[1,1,1.2],size=(num,3))
        r=Rotation.from_euler("xyz",angles,degrees=True)
        v=np.tile(mesh.vertices,(num,1,1))
        v[:,n:]=base@r.as_matrix().transpose(0,2,1)+pivot+offsets[:,None]
        # Check small neighboring displacements too. A grazing solution may fail
        # after vertex quantization or a different BVH traversal in Blender.
        for shift in (0.,-.025,.025):
            x=v.copy()
            x[:,n:,0]+=shift
            hits=detect(k,gpu(x),faces).cpu().numpy()
            bad=np.bincount(hits[:,0],minlength=num)>0
            valid=~bad if shift==0. else valid&~bad
        for i in np.flatnonzero(valid):
            gap=float(cKDTree(v[i,n:]).query(grip)[0].min())
            if not .1<=gap<=.85:continue
            cost=float(10*r.magnitude()[i]+np.linalg.norm(offsets[i]))
            if best is None or cost<best[0]:
                best=cost,r[i].as_matrix(),offsets[i],dict(degrees=angles[i].tolist(),
                        translation=offsets[i].tolist(),rest_vertex_gap_px=gap)
    if best is None:raise ValueError("Could not clear the basket in the bind pose")
    return best[1:]


def rebind(mesh,skin,n,j,r,offset):
    """A constant child transform cancels the new bind placement even between keys."""
    if ("Basket.Shell" in skin.names or not 0<n<len(mesh.vertices) or len(skin.names)>=256 or
        not np.all(skin.ids[n:,0]==j) or not np.allclose(skin.weights[n:,0],1.) or
        np.any((mesh.faces<n).any(1)&(mesh.faces>=n).any(1))):
        raise ValueError("Expected a separate rigid basket")
    if not np.allclose(r.T@r,np.eye(3)) or np.linalg.det(r)<0:raise ValueError("Invalid rotation")
    pivot=skin.tips[j]
    joint=pivot+offset
    tip=joint+r@(skin.joints[j]-pivot)
    world=skin.world[:,j]@r.T
    pos=skin.pos[:,j]+skin.world[:,j]@(pivot-skin.joints[j])
    out=mesh.copy()
    out.vertices[n:]=(mesh.vertices[n:]-pivot)@r.T+joint
    ids=skin.ids.copy()
    ids[n:,0]=len(skin.names)
    rig=replace(skin,ids=ids,names=skin.names+["Basket.Shell"],parents=skin.parents+[j],
                joints=np.vstack((skin.joints,joint)),tips=np.vstack((skin.tips,tip)),
                world=np.concatenate((skin.world,world[:,None]),axis=1),
                pos=np.concatenate((skin.pos,pos[:,None]),axis=1))
    return out,rig


def reuse_atlas(source,dest,mesh,updated,scale,n=None,r=None):
    """Recover the baked primitive without carrying over the original animation buffers."""
    tree,buf=read_glb(source)
    primitive=tree["meshes"][0]["primitives"][0]
    attr=primitive["attributes"]
    if (primitive["indices"]!=0 or [attr[k] for k in ("POSITION","TEXCOORD_0","NORMAL")]!=[1,2,3]
        or {a["bufferView"] for a in tree["accessors"][:4]}!={0,1,3,4} or tree["images"][0]["bufferView"]!=2):
        raise ValueError("Expected the pipeline's atlas layout")
    for k in ("animations","skins","nodes","scene","scenes"):tree.pop(k)
    for k in ("JOINTS_0","WEIGHTS_0"):del attr[k]
    tree["accessors"]=tree["accessors"][:4]
    tree["bufferViews"]=tree["bufferViews"][:5]
    size=max(a.get("byteOffset",0)+a["byteLength"] for a in tree["bufferViews"])
    buf=bytearray(buf[:(size+3)//4*4])
    v=accessor(tree,buf,attr["POSITION"])
    normal=accessor(tree,buf,attr["NORMAL"])
    dist,indices=cKDTree(mesh.vertices).query(v@TO_GLTF/scale)
    if dist.max()>.0002 or len(np.unique(indices))!=len(mesh.vertices):raise ValueError("Different source")
    if not np.array_equal(mesh.faces,updated.faces):raise ValueError("Topology changed")
    if n is not None:
        item=indices>=n
        normal[item]=normal[item]@TO_GLTF@r.T@TO_GLTF.T
    else:
        moved=np.any(mesh.vertices!=updated.vertices,axis=1)
        item=moved[indices]
        affected=np.unique(mesh.faces[moved[mesh.faces].any(1)])
        update=np.isin(indices,affected)
        normal[update]=updated.vertex_normals[indices[update]]@TO_GLTF.T
    v[item]=updated.vertices[indices[item]]@TO_GLTF.T*scale
    for key,values in (("POSITION",v),("NORMAL",normal)):
        tree["accessors"][attr[key]].update(min=values.min(0).tolist(),max=values.max(0).tolist())
    tree.update(scene=0,scenes=[dict(nodes=[0])],nodes=[dict(mesh=0)])
    save_glb(tree,buf,dest)


def solve(unit,parent,version):
    name=unit.name
    start=time.monotonic()
    def tick(v):print(name,round(time.monotonic()-start,1),v,flush=True)
    src=output_folder(parent,name)
    dest=output_folder(version,name)
    if dest.exists():raise FileExistsError(dest)
    if not verified(src):raise ValueError("Incomplete source")
    record=json.loads((src/"report.json").read_bytes())
    meta=json.loads((src/"basket.json").read_bytes())
    seq=PixelCentre(unit)
    prev,_=previous(unit)
    if json.loads(json.dumps(seq.manifest()))!=record["registration"] or sha(prev/"walk.glb")!=record["previous_hash"]:
        raise ValueError("References changed")
    scale=seq.orbit.meters_per_pixel
    mesh=load_surface(src,scale)
    skin=Skin.load(src/"skin.npz")
    validate_parent(src,mesh,skin,scale)
    n=meta["body_vertices"]
    j=skin.names.index(meta["joint"])
    r,offset,control=choose(mesh,skin,n,j)
    tick(control)
    out,rig=rebind(mesh,skin,n,j,r,offset)
    dest.mkdir(parents=True)
    reuse_atlas(src/"walk.glb",dest/"model.glb",mesh,out,scale,n,r)
    rig.export(out.vertices,dest,unit,scale)
    validate_parent(dest,out,rig,scale)
    a,b=playback(src/"walk.glb"),playback(dest/"walk.glb")
    delta=float(np.linalg.norm(a[0]-b[0],axis=2).max()/scale)
    if delta>.0002 or any(not np.array_equal(x,y) for x,y in zip(a[1:4],b[1:4])):
        raise ValueError(f"Geometry, UV or texture changed {delta}")
    del a,b
    tick(("peak_motion_error_px",delta))
    meta.update(grip_joint=skin.names[j],joint=rig.names[-1])
    save(dest/"basket.json",meta)
    save(dest/"parent.json",dict(version=parent,hash=record["hashes"]["walk.glb"],motion_error_px=delta,**control))
    np.savez(dest/"surface.npz",v=out.vertices,f=out.faces)
    rig.save(dest/"skin.npz")
    assess(unit,seq,native(ROOT),record["angle"],record["bind"],rig,prev,dest,tick,4,True)


if __name__=="__main__":
    from refine_carried import SUPPORTED
    parser=argparse.ArgumentParser()
    parser.add_argument("--version",required=True)
    parser.add_argument("--parent",required=True)
    parser.add_argument("names",nargs="+",choices=SUPPORTED)
    args=parser.parse_args()
    device=os.environ.get("CUDA_VISIBLE_DEVICES")
    throttle(2)
    if device is None:os.environ.pop("CUDA_VISIBLE_DEVICES",None)
    else:os.environ["CUDA_VISIBLE_DEVICES"]=device
    torch.set_num_threads(1)
    units=discover(ASSETS)
    for name in args.names:solve(units[name],args.parent,args.version)