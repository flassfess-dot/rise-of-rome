"""Fit nine seed faces per shield and register all original walking frames."""
from pathlib import Path
import numpy as np
from refine_source import ROOT,ASSETS,PixelCentre,discover
from night_review import playback
from night_worker import sha
from rig_gltf import read_mesh,TO_GLTF
from night_hull import native
from refine_shield_fit import face_pass,visible


import os
LABEL=os.environ.get("ROR_PARTS_RUN","parts_v1537")
if not LABEL.startswith("parts_v1537") or not LABEL.replace("_","").isalnum():
    raise ValueError("Invalid run name")
ROOT5=ROOT/'experiments'/LABEL
SRC=ROOT/'experiments'/'textures_v1530'/'review'/'models'
def observe(nm,db):
    dest=ROOT5/nm
    path=SRC/nm/'walk.glb'
    seq=PixelCentre(db[nm])
    o=seq.orbit
    q,f,uv,rgb,_=playback(path)
    print(nm,sha(path)[:10],len(q),o.canvas_size,o.meters_per_pixel,flush=True)
    src=np.load(dest/'mesh.npz')
    if (len(q)!=seq.period or not np.array_equal(f,src['f']) or
        not np.array_equal(read_mesh(path)[0]@TO_GLTF.T,src['v'])):
        raise ValueError('Source no longer matches the P3-SAM input')
    np.savez(dest/'observed.npz',q=q,ref=np.stack([[np.asarray(seq.frame(d,t)) for t in range(seq.period)] for d in range(32)]),
             basis=np.array([o.basis(d,30) for d in range(32)]),scale=o.meters_per_pixel,anchor=o.anchor,sha=sha(path))

PROFILES={
    "broadsword":([.199,-.261,1.145],[.05,-1,.01],.293,.294,.10),
    "hoplite":([.21,-.37,.927],[.39,-.89,.215],.374,.564,.094),
    "phalanx":([.223,-.19,.982],[.06,-1,.035],.321,.525,.16),
    "slinger":([.342,-.08,.975],[.86,-.29,.43],.199,.20,.045),
    "heavy_cavalry":([.299,-.461,1.746],[.58,-.71,.42],.288,.29,.066),
}
def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)
def basis(axis):
    x=unit(np.cross([0,0,1.],axis))
    return np.stack([x,np.cross(unit(axis),x),unit(axis)],axis=1)
def samples(name,root):
    data=np.load(root/name/'mesh.npz')
    q=data["v"][:,[0,2,1]]*[1,-1,1]
    f=data["f"]
    c,n,w,h,z=PROFILES[name]
    R=basis(n)
    v=(q-c)@R
    points=v[f].mean(axis=1)
    x,y,a=points.T
    valid=(abs(x)<w*1.05)&(abs(y)<h*1.05)&(a>-.075)&(a<z+.10)
    norm=unit(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]))
    prompts=[]
    points2=points.copy()
    points2[:,2]*=.48
    for u,r in [(0,0),(.68,0),(-.69,.06),(0,.62),(.13,-.65),(.49,.49),(-.46,-.43),(.33,-.74),(-.38,.8)]:
        goal=np.array([u*w,r*h,z*(1-(u*u+r*r)*.71)*.48])
        dist=np.linalg.norm(points2-goal,axis=1)
        ix=np.argmin(dist+np.where(valid&(norm[:,2]>.37),0,1))
        prompts.append(ix)
    np.savez(root/name/'picks.npz',face=np.asarray(prompts)[None,:])

def prepare(name):
    folder=ROOT5/name
    folder.mkdir(exist_ok=True,parents=True)
    path=SRC/name/'walk.glb'
    v,_,f,*_=read_mesh(path)
    np.savez(folder/'mesh.npz',v=np.ascontiguousarray(v@TO_GLTF.T,dtype=np.float32),f=f.astype(np.int32))
    samples(name,ROOT5)
