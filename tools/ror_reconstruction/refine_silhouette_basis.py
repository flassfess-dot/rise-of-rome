"""Adapt older skeleton-only clips to the same motion and topology checks as corrective rigs."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from refine_correct import schedule
from refine_fit import Skin
from refine_polish import validate_parent

STATIC=("stone_thrower","artifact")
SUPPORTED=(*STATIC,"crocodile","trireme")


def largest(vertices,faces):
    a,b,c=np.array(faces).T
    edges=coo_matrix((np.ones(3*len(a),bool),(np.r_[a,b,c],np.r_[b,c,a])),shape=(vertices,vertices))
    _,groups=connected_components(edges,directed=False)
    return groups==np.bincount(groups).argmax()


def initialize(src,mesh,scale,skin=None):
    if src.name not in SUPPORTED:raise ValueError("Check rig type")
    if skin is None:skin=Skin.load(src/"skin.npz")
    validate_parent(src,mesh,skin,scale)
    xyz=skin.points(mesh.vertices)
    knots=4 if src.name in STATIC else min(24,len(xyz))
    q=np.zeros((knots,len(mesh.vertices),3),np.float32)
    active=largest(len(mesh.vertices),mesh.faces)
    if src.name=="trireme":
        names=np.asarray(skin.names)
        if names[0]!="Hull":raise ValueError("Missing hull")
        sail=np.char.startswith(names,"Sail.")
        active&=np.all(sail[skin.ids]|(skin.weights==0),axis=1)
        if not active.any() or np.any(active[skin.ids[:,0]==0]):raise ValueError("No pure sail weights")
    if src.name=="stone_thrower":
        import json
        fixed=json.loads((src/"binding.json").read_bytes())["vertices"]
        active[fixed]=False
    data=dict(base=mesh.vertices,shape=q,weights=schedule(len(xyz),knots),points=xyz,scale=scale)
    return data,active


def verify_extension(source,surface):
    """Prove that adding shape targets leaves the original streams intact."""
    from rig_gltf import read_glb,accessor
    tree,raw=read_glb(source)
    result,after=read_glb(surface)
    if (not after.startswith(raw) or any(result.get(k)!=tree.get(k) for k in (
            "nodes","skins","images","samplers","textures","materials","scenes"))):
        raise ValueError("Changed original binary or rig")
    for j in range(len(tree["accessors"])):
        if not np.array_equal(accessor(tree,raw,j),accessor(result,after,j)):
            raise ValueError("Altered original accessor")
    clip,=result["animations"]
    entry=clip["channels"].pop()
    if entry["target"]["path"]!="weights" or entry["sampler"]!=len(clip["samplers"])-1:
        raise ValueError("Unexpected animation channel")
    clip["samplers"].pop()
    mesh,=result["meshes"]
    part,=mesh["primitives"]
    targets=part.pop("targets")
    if len(targets)!=len(mesh.pop("weights")):raise ValueError("Inconsistent target counts")
    mesh["extras"].pop("targetNames")
    if not mesh["extras"] and "extras" not in tree["meshes"][0]:mesh.pop("extras")
    if result["animations"]!=tree["animations"] or result["meshes"]!=tree["meshes"]:
        raise ValueError("Original mesh or motion changed")


def separating_margin(a,b):
    """Include the six in-plane axes that separate disjoint coplanar faces."""
    e=a-np.roll(a,1,axis=1)
    f=b-np.roll(b,1,axis=1)
    n=np.cross(e[:,0],e[:,1])[:,None]
    m=np.cross(f[:,0],f[:,1])[:,None]
    axes=np.concatenate((n,m,np.cross(e[:,:,None],f[:,None]).reshape(-1,9,3),
                         np.cross(n,e),np.cross(m,f)),axis=1)
    length=np.linalg.norm(axes,axis=2,keepdims=True)
    normal=axes/np.maximum(length,1.e-14)
    x=a@normal.transpose(0,2,1)
    y=b@normal.transpose(0,2,1)
    return np.maximum(x.min(1)-y.max(1),y.min(1)-x.max(1)).max(1)


class FixedHull:
    """Prove separation in rest space only for unchanged, exclusively Hull-weighted faces."""
    def __init__(self,mesh,skin,active):
        if skin.names[0]!="Hull":raise ValueError("No rigid hull")
        self.v=np.asarray(mesh.vertices,dtype=float)
        self.faces=np.asarray(mesh.faces)
        self.rigid=(skin.ids[:,0]==0)&(skin.weights[:,0]==1)&np.all(skin.weights[:,1:]==0,axis=1)
        if np.any(active&self.rigid):raise ValueError("Hull cannot be edited")

    def check(self,hits):
        if not len(hits):return np.ones(0,bool),{}
        fixed=self.rigid[self.faces].all(1)
        inside=fixed[hits[:,1:]].all(1)
        if not inside.any():return ~inside,{}
        ids=np.unique(np.sort(hits[inside,1:],axis=1),axis=0)
        pairs=self.faces[ids]
        margin=separating_margin(self.v[pairs[:,0]],self.v[pairs[:,1]])
        if not np.all(np.isfinite(margin)&(margin>1.e-8)):
            raise ValueError("Rigid triangle separation unproved")
        return ~inside,dict(triangle_pairs=len(ids),signals=int(inside.sum()),
                            minimum_px=float(margin.min()),times=len(np.unique(hits[inside,0])))

    def contacts(self,k,xyz,faces):
        from refine_contact import detect
        hits=detect(k,xyz,faces)
        if not len(hits):return hits
        keep,_=self.check(hits.cpu().numpy())
        return hits[keep]