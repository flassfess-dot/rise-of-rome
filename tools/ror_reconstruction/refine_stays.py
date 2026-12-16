"""Two front stays, with upper seats on the rail and moving feet at the harness."""
from dataclasses import replace
import json

import numpy as np
import trimesh

from refine_legs import skin_points
from refine_woodwork import path


# Measured in the registered chariot_archer coordinate system, x mirrored on the left.
# The first ring follows the local harness vertex on each side.
SEATS=((-43.441896,-20.097231,80.724581),(43.075763,-20.982033,81.726688))
PROFILE=(
    (46.51,-17.9,84.3,1.7325),
    (46.330768,-15.294624,87.820466,1.566091),
    (44.124331,-12.973708,92.340686,1.63118),
    (39.628230,-10.863417,97.230492,1.696648),
    (33.564762,-11.407219,101.999661,2.479832),
    (29.436771,-10.192854,109.223890,2.523295),
    (29.42,-9.85,117.7,2.16),
    (29.42,-9.85,124.,2.25),
)


def link(anchor,sign):
    if sign not in (-1,1):raise ValueError("Check front stay side")
    section=np.array(PROFILE)
    points=np.vstack([anchor+[1.57*sign,.1,0.],section[:,:3]*[sign,1.,1.]])
    rod=path(points,np.r_[1.3,section[:,3]])
    length=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=-1))]
    amount=1.-length/length[-1]
    return rod,np.r_[np.repeat(amount,12),1.,0.]


def binding(rig,anchor,amount):
    station=rig.names.index("Detail.Frame")
    order=np.argsort(-rig.weights[anchor])
    joints=rig.ids[anchor,order]
    coef=rig.weights[anchor,order]
    indices=np.tile([station,*joints[:3]],(len(amount),1)).astype(rig.ids.dtype)
    weights=np.column_stack([1.-amount,amount[:,None]*coef[:3]/coef[:3].sum()]).astype(rig.weights.dtype)
    indices[amount==1.]=joints
    weights[amount==1.]=coef
    if np.max(abs(weights.sum(1)-1.))>.00001 or weights.min()<0.:
        raise ValueError("Invalid harness blend")
    return indices,weights


def build(body,rig,shape,points,tags):
    if "Brace" in tags or not {"Rail","Horse","Hitch","Frame"}<=set(tags):raise ValueError("Check carriage")
    rods=[];quads=[];amounts=[];caps=[];starts=[]
    count=len(tags)
    for sign,seat in zip((-1,1),SEATS,strict=True):
        i,=np.flatnonzero((tags=="Horse")&(np.linalg.norm(body.vertices-seat,axis=1)<.00001))
        if np.max(np.abs(shape[:,i]))>.001:raise ValueError("Unstable seat")
        part,u=link(body.vertices[i],sign)
        ids,w=binding(rig,i,u)
        rods.append(part)
        quads.append(ids)
        amounts.append(w)
        caps.append([(count+np.flatnonzero(u==x)).tolist() for x in (1.,0.)])
        starts.append(int(i))
        count+=len(u)
    extra=trimesh.util.concatenate(rods)
    model=trimesh.util.concatenate([body,extra])
    ids=np.vstack(quads)
    weights=np.vstack(amounts)
    append=skin_points(extra.vertices,ids,weights,rig.joints,rig.world,rig.pos)
    a,b=extra.edges_unique.T
    stretch=np.linalg.norm(append[:,a]-append[:,b],axis=-1)/np.linalg.norm(extra.vertices[a]-extra.vertices[b],axis=-1)
    if (not .76<stretch.min()<=stretch.max()<1.30 or not model.is_volume
            or model.body_count!=body.body_count+2 or np.asarray(caps).shape!=(2,2,13)):
        raise ValueError("Deformed or loose front stays")
    info=dict(vertices=len(ids),faces=len(extra.faces),seats=starts,caps=caps,
              compression=float(stretch.min()),stretch=float(stretch.max()))
    skin=replace(rig,ids=np.vstack([rig.ids,ids]),weights=np.vstack([rig.weights,weights]))
    delta=np.pad(shape,((0,0),(0,len(ids)),(0,0)))
    actual=np.concatenate([points,append],axis=1)
    labels=np.r_[tags,np.full(len(ids),"Brace")]
    return model,skin,delta,actual,labels,info


def apply(source,body,rig,shape,points,tags):
    from night_worker import sha
    from refine_suite import verified
    from refine_fit import Skin
    if source.name!="chariot_archer" or not verified(source):raise ValueError("Unverified carriage")
    before=Skin.load(source/"skin.npz")
    with np.load(source/"surface.npz") as mesh,np.load(source/"standing.npz") as parts, \
            np.load(source/"correction.npz") as data:
        pairs=[(body.vertices,data["base"]),(body.faces,mesh["f"]),(tags,parts["roles"]),
               (points,data["points"]),(shape,data["shape"])]
        pairs.extend((getattr(before,key),value) for key,value in vars(rig).items())
        if any(not np.array_equal(a,b) for a,b in pairs):raise ValueError("Different joinery or track")
    result=build(body,rig,shape,points,tags)
    result[-1].update(source=sha(source/"walk.glb"),version=source.parent.name)
    return result


def tone(measured,light):
    """Keep local brightness variations but avoid bleeding the horse blanket onto the stays."""
    raw=measured.astype(float)
    ref=np.clip(.75*raw[...,0]+.25*raw[...,1],14.,180.)
    lum=np.clip(.79*ref+.21*light,18.,207.)
    warm=np.minimum(raw[...,0]*.91-raw[...,1],raw[...,1]-raw[...,2])
    mix=np.clip((warm-2.)/17.,0.,.56)
    copper=lum[...,None]*np.array([1.105,.685,.324])
    rgb=copper+(raw-copper).clip(-31.,32.)*mix[...,None]
    return np.rint(rgb.clip(0.,255.)).astype(np.uint8)


def export(source,seq,base,parent,body,rig,shape,tags,scale):
    from night_hull import render,native
    from refine_coach_paint import field_map
    from refine_color import samples,refine
    from refine_opening_uv import write
    from refine_source import ROOT
    from rig_gltf import read_mesh
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial import cKDTree
    side=128
    start=write(source/"unpainted.glb",base,parent,body,rig,shape,np.arange(len(parent.vertices)),
                np.arange(len(parent.faces)),scale,extent=side)
    _,_,_,_,old=read_mesh(source/"walk.glb")
    if len(old)!=start:raise ValueError("Check original atlas")
    xyz,_,faces,uv,raw=read_mesh(base)
    tex=raw.copy()
    tex[:start,:start]=old
    n=len(tex)
    error,index=cKDTree(body.vertices).query(xyz/scale)
    added=tags[index]=="Brace"
    if (error.max()>.0004 or np.ptp(added[faces].astype(int),axis=1).any()
            or np.any(uv[added]*(n-1)<start+4.) or np.any(uv[~added]*(n-1)>start-.9)):
        raise ValueError("Shared UV chart")
    # Orient the shading in model coordinates, independent of atlas seam orientation.
    normals=body.vertex_normals[index]
    level=normals[:,0]*np.sign(xyz[:,0])*.68-normals[:,1]*.54+normals[:,2]*.55
    light=np.clip(88.+level*61.+38.*np.maximum(0.,level)**8,30.,218.)
    lut=np.tile(np.arange(256,dtype=np.uint8)[None,:,None],(256,1,3))
    grid=np.column_stack([uv*(n-1)-start,np.ones(len(uv))])
    values=np.ascontiguousarray(np.column_stack([light/255.,np.full(len(light),.5)]),np.float32)
    visible=render(native(ROOT),grid,faces[added[faces[:,0]]],values,lut,side)
    mask=visible[:,:,3]>0
    if mask.sum()<600:raise ValueError("Unpacked front stays")
    near=distance_transform_edt(~mask,return_distances=False,return_indices=True)
    seed=visible[:,:,0][tuple(near)].astype(float)
    rays,_=samples(seq,30,base,rows=seq.period,cap=seq.period*32*seq.orbit.canvas_size**2)
    sub=rays[(rays[:,:2]*(n-1)>=start).all(1)].clone()
    del rays
    sub[:,:2]=(sub[:,:2]*(n-1)-start)/(side-1)
    if len(sub)<1000 or sub[:,:2].max()>1.:raise ValueError("Missing surface evidence")
    prior=np.rint(seed[:,:,None]*[1.105,.685,.324]).clip(0,255).astype(np.uint8)
    observed=refine(prior,sub,passes=45,diffusion=.16,anchor=.13,robust_floor=3.8)
    tex[start:,start:]=tone(observed,seed)
    record=json.loads((source/"corrective.json").read_bytes())
    tile=record["standing"]["tile"]
    tile["braces"]=dict(side=side,views=32,phases=seq.period,rays=len(sub),texels=int(mask.sum()))
    mapping=field_map(base,body,tags,rig,scale)[-1]
    return tex,tile,record["texture"],mapping