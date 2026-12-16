"""Connect visible intervals of a measured sprite trace to a closed, moving surface."""
from dataclasses import replace
import json

import numpy as np
import trimesh

from night_worker import sha
from refine_correct import schedule
from refine_fit import Skin
from refine_source import output_folder
from refine_suite import verified


# Local triangle pairs calibrated against the unmodified driver at 45 poses.
# Each interval follows the surrounding animation. Occluded intervals remain solid.
PAIRS=((35888,23977),(35347,42069),(40765,44717))
FIRST=5.25


def unit(v):
    return v/np.linalg.norm(v,axis=-1,keepdims=True)


def sleeve(mesh,fa,fb,offset,rad):
    f=mesh.faces
    v=mesh.vertices
    ia,ib=f[fa],f[fb,::-1]
    a,b=v[ia].mean(0),v[ib].mean(0)
    d=unit(b-a)
    u=unit(np.cross(d,[0.,0.,1.]))
    w=np.cross(d,u)
    tau=2*np.pi
    sides=9
    angle=np.arange(sides)*tau/sides
    rim=np.cos(angle)[:,None]*u+np.sin(angle)[:,None]*w
    length=np.linalg.norm(a-b)
    if length<=2*FIRST:raise ValueError('Insufficient space for the transition')
    t=np.linspace(FIRST,length-FIRST,max(3,1+int(np.round((length-2*FIRST)/2.3))))/length
    shape=(1.-t[:,None])*a+t[:,None]*b
    na,nb=mesh.face_normals[[fa,fb]]
    shape[0]+=.56*(na-na@d*d)
    shape[-1]+=.56*(nb-nb@d*d)
    radius=np.full(len(t),rad)
    radius[[0,-1]]*=.77
    xyz=(shape[:,None,:]+radius[:,None,None]*rim).reshape(-1,3)
    ids=np.arange(offset,offset+len(xyz)).reshape(len(t),sides)
    faces=[]
    def cap(tri,ring,flip):
        # Match the triangular boundary to a ring, preserving winding and index order.
        target=v[tri]-v[tri].mean(0)
        scores=[(unit(target)*rim[(np.arange(3)*3+k)%sides]).sum() for k in range(sides)]
        r=np.roll(ring,-np.argmax(scores))
        for i in range(3):
            j=(i+1)%3
            k=3*i
            q,p=tri[i],tri[j]
            new=[[q,p,r[k+1]],[p,r[k+2],r[k+1]],[p,r[(k+3)%sides],r[k+2]],[q,r[k+1],r[k]]]
            faces.extend([x[::-1] if flip else x for x in new])
    cap(ia,ids[0],False)
    cap(ib,ids[-1],True)
    for lower,upper in zip(ids,ids[1:]):
        for i in range(sides):
            j=(i+1)%sides
            faces.extend([[lower[i],lower[j],upper[j]],[lower[i],upper[j],upper[i]]])
    return xyz,np.asarray(faces),np.repeat(t,sides)

def merge_weights(joints,coeff):
    """The same bone may influence both ends. glTF permits it only once per vertex."""
    ids=joints.copy()
    w=coeff.copy()
    for i in range(1,ids.shape[1]):
        for j in range(i):
            same=ids[:,j]==ids[:,i]
            w[same,j]+=w[same,i]
            w[same,i]=0.
    ids[w==0.]=0
    return ids,w/w.sum(1,keepdims=True)


def animate(mesh,rig,pts,fa,fb,xyz,t,knots):
    ids=mesh.faces[[fa,fb]]
    end=pts[:,ids].mean(2)
    a,b=mesh.vertices[ids].mean(1)
    right=t[:,None]
    left=1.-right
    centre=left*a+right*b
    target=xyz-centre+left*end[:,0:1]+right*end[:,1:2]
    pair=[]
    scores=[]
    for face in ids:
        score=np.bincount(rig.ids[face].ravel(),rig.weights[face].ravel(),minlength=len(rig.names))
        best=np.argsort(-score)[:2]
        pair.append(best)
        scores.append(score[best]/score[best].sum())
    joints=np.broadcast_to(np.hstack(pair),(len(xyz),4)).copy()
    coeff=np.hstack([left*scores[0],right*scores[1]])
    joints,coeff=merge_weights(joints,coeff)
    R=(rig.world[:,joints]*coeff[...,None,None]).sum(2)
    pos=(rig.pos[:,joints]*coeff[...,None]).sum(2)
    rest=(rig.world[:,joints]@rig.joints[joints][...,None])[...,0]
    offset=pos-(rest*coeff[...,None]).sum(2)
    expected=np.linalg.solve(R,(target-offset)[...,None])[...,0]-xyz
    control=schedule(len(pts),knots)
    delta=(np.linalg.pinv(control)@expected.reshape(len(pts),-1)).reshape(knots,-1,3)
    delta/=np.maximum(1.,np.linalg.norm(delta,axis=2,keepdims=True)/.97)
    corrected=xyz+(control@delta.reshape(knots,-1)).reshape(len(pts),-1,3)
    actual=(R@corrected[...,None])[...,0]+offset
    return joints,coeff,delta,actual

def join(mesh,rig,shape,pts,links):
    f=mesh.faces
    n=len(mesh.vertices)
    extra=[]
    matrices=[]
    controls=[]
    track=[]
    ids=[]
    weights=[]
    trimmed=np.asarray([z for a,b,r in links for z in [a,b]])
    if len(trimmed)!=len(np.unique(trimmed)):raise ValueError("Shared end face")
    keep=np.ones(len(f),bool)
    keep[trimmed]=False
    for a,b,r in links:
        xyz,block,t=sleeve(mesh,a,b,n,r)
        bones,scores,delta,actual=animate(mesh,rig,pts,a,b,xyz,t,len(shape))
        extra.append(xyz)
        matrices.append(block)
        controls.append(delta)
        track.append(actual)
        ids.append(bones)
        weights.append(scores)
        n+=len(xyz)
    full=np.vstack([mesh.vertices,*extra])
    faces=np.vstack([f[keep],*matrices])
    body=trimesh.Trimesh(full,faces,process=False)
    skin=replace(rig,ids=np.vstack([rig.ids,*ids]),weights=np.vstack([rig.weights,*weights]))
    final=np.concatenate([shape,*controls],axis=1).astype(shape.dtype)
    actual=np.concatenate([pts,*track],axis=1).astype(pts.dtype)
    return body,skin,final,actual,keep



def trace_record(folder):
    record=json.loads((folder/"trace.json").read_bytes())
    src=output_folder(record["version"],folder.name)
    if (folder.name!="chariot_archer" or not verified(src) or sha(src/"walk.glb")!=record["source"]
            or sha(folder/"trace.npz")!=record["hash"] or record["period"]!=45 or record["views"]!=32):
        raise ValueError("Stale measurement")
    with np.load(folder/"trace.npz") as data:lines=data["lines"]
    if (lines.shape!=(45,10) or not np.isfinite(lines).all() or (lines[:,8]<=300).any()
            or record["radius"]!=round(float(lines[:,6].mean()),2)
            or not .63<record["radius"]<.81):
        raise ValueError("Check visual support for trace")
    record.update(measurement=folder.parent.name)
    return src,record,lines


def reconstruct(mesh,rig,shape,pts,tags,lines,radius):
    ids=mesh.faces[np.array(PAIRS).ravel()]
    if np.any(tags[ids]!="Driver"):raise ValueError("Expected faces on the driver")
    ends=pts[:,ids].mean(2)
    a,b=lines[:,:3],lines[:,3:6]
    d=(b-a)[:,None]
    offset=ends-a[:,None]
    along=(offset*d).sum(-1)/(d*d).sum(-1)
    spread=np.linalg.norm(offset-d*along[...,None],axis=-1)
    if (np.max(abs(along-[.126,.19,.219,.4,.54,.932]))>.055 or spread.mean(0).max()>4.2
            or np.any(np.diff(along,axis=1)<=0)):
        raise ValueError("Misregistered trace anchors")
    body,skin,delta,actual,keep=join(mesh,rig,shape,pts,[(a,b,radius) for a,b in PAIRS])
    if (not body.is_volume or body.body_count!=mesh.body_count or body.area_faces.min()<1.e-6
            or not np.array_equal(body.faces[:keep.sum()],mesh.faces[keep])):
        raise ValueError("Trace must be part of the existing figure")
    return body,skin,delta,actual,keep


def attach(folder,mesh,rig,shape,pts,tags,k,scale,tick):
    import torch
    from refine_contact import detect
    from refine_contours import gpu
    from refine_guard_correct import guard
    src,record,lines=trace_record(folder)
    old=Skin.load(src/"skin.npz")
    with np.load(src/"correction.npz") as ref,np.load(src/"standing.npz") as labels,np.load(src/"surface.npz") as surface:
        if (not np.array_equal(tags,labels["roles"]) or not np.array_equal(mesh.vertices,ref["base"])
                or not np.array_equal(surface["f"],mesh.faces) or not np.array_equal(shape,ref["shape"])
                or not np.array_equal(pts,ref["points"])
                or not all(np.array_equal(getattr(rig,key),v) for key,v in vars(old).items())):
            raise ValueError("Changed source of fine details")
    body,skin,delta,actual,keep=reconstruct(mesh,rig,shape,pts,tags,lines,record["radius"])
    if len(detect(k,gpu(body.vertices*scale)[None].contiguous(),gpu(body.faces,torch.int32))):
        raise ValueError("Rest intersection at the new detail")
    checked,positions,bounds=guard(body,skin,delta,tick,gradual=True)
    if (not np.array_equal(checked,delta) or np.max(abs(actual-positions))>.001):
        raise ValueError("Unexpected change to the original controls")
    record.update(vertices=len(body.vertices)-len(mesh.vertices),removed=int((~keep).sum()))
    return body,skin,delta,actual,keep,record,bounds


def export(source,record,target,mesh,body,skin,delta,keep,scale):
    from refine_opening_uv import write
    from rig_gltf import read_mesh
    tile=write(source/"walk.glb",target,mesh,body,skin,delta,np.arange(len(body.vertices)),
               np.flatnonzero(keep),scale,extent=128)
    tex=read_mesh(target)[-1].copy()
    tex[tile:,tile:]=record["colour"]
    meta=json.loads((source/"corrective.json").read_bytes())
    old=meta["standing"]["tile"]
    old.update(trace_side=len(tex)-tile)
    return tex,old,meta["texture"]