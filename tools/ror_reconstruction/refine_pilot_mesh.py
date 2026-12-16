"""Bring the approved, oriented pilot rigs into the pixel-space solver."""
from dataclasses import replace
from pathlib import Path
import numpy as np
import trimesh

from night_worker import sha
from refine_fit import Skin
from refine_source import PixelCentre,ASSETS,discover
from rig_gltf import read_glb,read_mesh,accessor,joint_frames,TO_GLTF

PILOTS={
    "villager_default":("villager-walk-drape","villager",30,"43faa2a376cf6b9db84d684767b6c8ec470f48d42931d0ec74c0a3c9202120cf"),
    "lion":("lion-walk-verified","lion",30,"9b2e63d2db20f79e34a10dbb58dc6aab4b4683663618f36d7a8ff926eab02943"),
    "priest":("priest-walk-robe","priest",31,"4a6bab33f84eb761565d4f263ec77fd486897232ce989f8f5728de0dcef3ade4"),
}
SCALE=.011


def pilotpath(n):
    directory,file,_,key=PILOTS[n]
    path=Path(__file__).resolve().parents[2]/"assets/converted/reconstruction"/directory/(file+"-rig.glb")
    if sha(path)!=key:
        raise ValueError(f"Different source rig for {n}")
    return path


def pilot_mesh(n):
    """Reconstruct the original pose stream, including non-square colour maps."""
    from night_review import playback
    path=pilotpath(n)
    if n!="priest":
        return playback(path)
    tree,data=read_glb(path)
    v,_,f,uv,rgb=read_mesh(path)
    attrs=tree["meshes"][0]["primitives"][0]["attributes"]
    ids=accessor(tree,data,attrs["JOINTS_0"])
    w=accessor(tree,data,attrs["WEIGHTS_0"])
    rot,pos=joint_frames(tree,data)
    if not np.allclose(w.sum(1),1) or tree["meshes"][0]["primitives"][0].get("targets"):
        raise ValueError("Check skin and corrective tracks")
    xyz=np.stack([(w[:,:,None]*(np.einsum("vkij,vj->vki",r[ids],v)+t[ids])).sum(1)
                  for r,t in zip(rot,pos)])
    if not np.isfinite(xyz).all() or not np.isfinite(uv).all() or f.min()<0 or f.max()>=len(v):
        raise ValueError("Invalid pilot surface")
    h,b=rgb.shape[:2]
    side=max(h,b)
    uv=uv.copy()
    uv*=np.array([b-1,h-1])/(side-1)
    rgb=np.pad(rgb,((0,side-h),(0,side-b),(0,0)),mode="edge")
    return xyz,np.ascontiguousarray(f),np.ascontiguousarray(uv),np.ascontiguousarray(rgb),None


def pivots(inverse):
    """Inverse bind matrices include bone orientation, including at the root."""
    return np.linalg.inv(inverse.astype(float))[:,:3,3]@TO_GLTF/SCALE


def check_seams(ids,weights,ref,split,joints):
    # Some duplicate vertices store the same bone in a different slot.
    dense=np.zeros((len(ids),joints))
    np.add.at(dense,(np.arange(len(ids))[:,None],ids),weights)
    if not np.array_equal(dense[ref[split]],dense) or not np.allclose(dense.sum(1),1.):
        raise ValueError("Inconsistent skin across an atlas seam")


def unpack(n):
    path=pilotpath(n)
    v,_,f,uv,rgb=read_mesh(path)
    scale=SCALE
    x,ref,split=np.unique(v,axis=0,return_index=True,return_inverse=True)
    split=split.reshape(-1)
    mesh=trimesh.Trimesh(x.astype(float)/scale,split[f],process=False)
    tree,data=read_glb(path)
    skin,=tree["skins"]
    nodes=skin["joints"]
    parents={c:j for j,k in enumerate(nodes) for c in tree["nodes"][k].get("children",[])}
    parent=[parents.get(k,-1) for k in nodes]
    names=[tree["nodes"][k]["name"] for k in nodes]
    inv=accessor(tree,data,skin["inverseBindMatrices"]).reshape(-1,4,4).transpose(0,2,1)
    j=pivots(inv)
    rot,trans=joint_frames(tree,data)
    w=rot.astype(float)
    pos=(w@j[None,:,:,None])[...,0]+trans.astype(float)/scale
    attrs=tree["meshes"][0]["primitives"][0]["attributes"]
    ids=accessor(tree,data,attrs["JOINTS_0"])
    weights=accessor(tree,data,attrs["WEIGHTS_0"])
    check_seams(ids,weights,ref,split,len(nodes))
    if parent[0]!=-1 or any(p<0 or p>=i for i,p in enumerate(parent) if i):
        raise ValueError("Expected a single ordered skeleton")
    sk=Skin(names,parent,j,j.copy(),ids[ref].astype(np.int32),weights[ref].astype(float),w,pos)
    return mesh,sk,split,f,uv,rgb


def simplify(mesh,sk,split,f,uv,bound):
    """Collapse very short edges satisfying the link condition. Preserve UV seams."""
    x=mesh.vertices
    e=mesh.edges_unique
    short=np.flatnonzero(mesh.edges_unique_length<bound)
    mapping=np.arange(len(x))
    neighbors=list(map(set,mesh.vertex_neighbors))
    for k in short[np.argsort(mesh.edges_unique_length[short])]:
        a,b=mapping[e[k]]
        if a==b or len(neighbors[a]&neighbors[b])!=2:continue
        mapping[mapping==b]=a
        nb=(neighbors[a]|neighbors[b])-{a,b}
        for j in nb:
            neighbors[j].discard(b)
            neighbors[j].add(a)
        neighbors[a]=nb
    idx,links=np.unique(mapping,return_inverse=True)
    links=links.reshape(-1)
    w=links[split]
    mask=np.min(np.diff(np.sort(w[f],axis=1),axis=1),axis=1)>0
    used,tri=np.unique(f[mask],return_inverse=True)
    tri=tri.reshape(-1,3)
    v=(x[idx]*SCALE).astype('f').astype(float)/SCALE
    m=trimesh.Trimesh(v,w[used][tri],process=False)
    if (not m.is_volume or m.euler_number!=mesh.euler_number or
            len(mesh.faces)-len(m.faces)!=2*(len(x)-len(v)) or
            len(np.unique(np.round(v*SCALE,6),axis=0))!=len(v)):
        raise ValueError("Check collapsed edges and seam connectivity")
    return m,replace(sk,ids=sk.ids[idx],weights=sk.weights[idx]),w[used],tri,uv[used],idx


def load(n):
    unit=discover(ASSETS)[n]
    seq=PixelCentre(unit)
    mesh,sk,split,f,uv,image=unpack(n)
    if seq.orbit.meters_per_pixel!=SCALE or len(sk.world)!=seq.period:
        raise ValueError("Wrong pose count or scale")
    m,s,sp,tri,u,_=simplify(mesh,sk,split,f,uv,.08)
    return seq,m,s,sp,tri,u,image