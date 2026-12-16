"""Calibrated lower timbers, swept handrail and raised shell for the single-horse archer."""
from dataclasses import replace

import numpy as np
from scipy.interpolate import PchipInterpolator
import trimesh

from night_worker import sha
from refine_woodwork import rings,path
from refine_fit import Skin
from refine_suite import verified


def timber(rows,s):
    """Sections are (y, centre x, half width, low z, high z) in registered pixels."""
    y,x,half,lo,hi=np.asarray(rows,float).T
    z,h=(lo+hi)*.5,(hi-lo)*.5
    contour=np.array([[1,.70],[.80,1],[-.80,1],[-1,.70],[-1,-.70],[-.80,-1],[.80,-1],[1,-.70]])
    side=x[:,None]+half[:,None]*contour[None,:,0]
    top=z[:,None]+h[:,None]*contour[None,:,1]
    return rings(np.stack([s*side,np.broadcast_to(y[:,None],side.shape),top],-1))


def lower():
    # Recess the cross section at the hitch and at the foot of the front upright.
    inner=[[8.,33.1,2.3,49.,54.5],[14.,32.1,1.9,43.6,51.25],[22.,31.6,2.,40.5,51.5],
           [27.,30.6,3.3,39.7,53.9],[31.,29.,3.4,39.7,50.],[34.,28.4,3.6,39.4,44.1],
           [37.,28.2,3.4,39.4,43.2],[42.,29.,4.,39.2,43.3],[46.,30.,5.6,39.,47.2],
           [53.,33.,6.2,38.2,53.9],[65.,36.,6.,38.2,53.9],[73.8,37.,5.6,38.,53.9]]
    outer=[[17.,49.,1.9,53.,59.],[23.,50.4,3.7,48.,58.3],[30.,51.2,4.2,44.,55.7],[35.,49.7,5.1,43.5,53.4],
           [40.,48.9,5.3,44.,51.75],[50.,48.26,4.72,44.9,51.75],[54.,48.32,4.79,45.3,51.89],[56.,48.3,4.78,45.45,55.25],
           [62.,48.33,4.8,45.9,55.39],[68.,48.7,4.9,46.1,55.5],[73.7,48.6,4.8,48.4,57.7],
           [78.,48.57,4.72,48.25,57.3],[80.65,48.56,4.46,48.18,54.1]]
    return [("Frame",timber(rows,s)) for rows in (inner,outer) for s in (-1,1)]


def reprofile(model,labels,y=60.):
    body=model.copy()
    ids=np.flatnonzero(labels=="Rail")[:1046]
    if len(ids)!=1046 or np.any(np.diff(ids)!=1):raise ValueError("Check rail partition")
    c=model.vertices[ids[:-2]].reshape(87,12,3).mean(1)
    ws=np.array([[19,55.8,9.,123.7],[22,56.2,19.,122.7],[25,55.6,29.,122.1],[28,52.3,36.,122.2],
                [31,48.9,42.,122.8],[34,47.,y-7.5,123.2],[37,46.6,y-3.1,121.5],
                [40,46.6,y-1.6,116.],[42,46.8,y-.5,111.],[43,46.9,y,108.5]])
    x=PchipInterpolator(ws[:,0],ws[:,1:],axis=0)(np.arange(19,44))
    c[62:]=x
    c[:25]=x[::-1]*[-1.,1.,1.]
    m=path(c,np.interp(abs(np.arange(87)-43),[0,16,19,24,29,34,41,43],[3.02,3.02,2.7,2.62,3.25,3.55,3.32,2.2]))
    if not np.array_equal(m.faces,body.faces[np.isin(body.faces[:,0],ids)]-ids[0]):raise ValueError("Check rail topology")
    body.vertices[ids]=m.vertices
    return body


def tips(model,labels,iy=87.6,iz=159.,oy=103.2,oz=153.7,r=3.85):
    body=model.copy()
    for s in [-1,1]:
        ids=np.flatnonzero((labels=='Trim')&(model.vertices[:,0]*s>0)&(model.vertices[:,1]>53.))
        for d,span in zip((-1,1),ids.reshape(2,38)):
            p=model.vertices[span[:-2]].reshape(3,12,3).mean(1)
            p[2]=[s*47.7,iy if d<0 else oy,iz if d<0 else oz]
            p[1]=p[0]*.56+p[2]*.44
            p[1,0]=s*48.3
            item=path(p,[2.32,2.88,r])
            if not np.array_equal(item.faces,body.faces[np.isin(body.faces[:,0],span)]-span[0]):raise ValueError("Check trim order")
            body.vertices[span]=item.vertices
    return body


def box(model,labels,a=32.,b=8.,c=31.):
    body=model.copy()
    ids=labels=="Body"
    x,y,z=body.vertices[ids].T
    dz=PchipInterpolator([-7.,7.,18.,43.,58.,76.,82.],[a,a,a*.94,b,b,c,c])(y.clip(-7.,82.))
    body.vertices[ids,2]=z+dz*np.clip((z-57.)/35.,0.,1.)
    return body


def build(parent,skin,shape,actual,labels):
    """Preserve all old indices, the driver's pose and the wheel tracks verbatim."""
    fixed=skin.names.index("Detail.Frame")
    old=parent.vertices
    body=box(tips(reprofile(parent,labels),labels),labels)
    moved=np.any(body.vertices!=old,1)
    if (set(labels[moved])!={"Body","Rail","Trim"} or np.any(shape[:,moved])
            or np.any(skin.ids[moved,0]!=fixed) or np.any(skin.weights[moved,0]!=1)):
        raise ValueError("Unexpected moving surface")
    beams=[t for _,t in lower()]
    body=trimesh.util.concatenate([body,*beams])
    n=len(body.vertices)-len(old)
    if (not body.is_volume or body.body_count!=parent.body_count+4
            or not np.array_equal(body.faces[:len(parent.faces)],parent.faces)
            or not body.unique_faces().all() or body.area_faces.min()<1.e-7):
        raise ValueError("Invalid closed woodwork")
    def append(a,value):
        extra=np.zeros((n,a.shape[1]),a.dtype)
        extra[:,0]=value
        return np.vstack([a,extra])
    rig=replace(skin,ids=append(skin.ids,fixed),weights=append(skin.weights,1.))
    points=np.pad(actual,((0,0),(0,n),(0,0)))
    points[:,np.flatnonzero(moved)]=body.vertices[:len(old)][moved]
    points[:,len(old):]=body.vertices[len(old):]
    shape=np.pad(shape,((0,0),(0,n),(0,0)))
    return body,rig,shape,points,np.r_[labels,np.full(n,"Frame")]


def apply(src,parent,rig,shape,actual,tags,k,scale):
    import torch
    from refine_contact import detect
    from refine_contours import gpu
    if src.name!="chariot_archer" or not verified(src):raise ValueError("Check finish source")
    skin=Skin.load(src/"skin.npz")
    with np.load(src/"correction.npz") as prev,np.load(src/"surface.npz") as surf,np.load(src/"standing.npz") as info:
        if (not all(np.array_equal(getattr(rig,key),v) for key,v in vars(skin).items())
                or not np.array_equal(parent.vertices,prev["base"]) or not np.array_equal(surf["f"],parent.faces)
                or not np.array_equal(shape,prev["shape"]) or not np.array_equal(tags,info["roles"])
                or not np.array_equal(actual,prev["points"]) or float(prev["scale"])!=scale):
            raise ValueError("Incompatible predecessor")
    body,skin,shape,points,labels=build(parent,skin,shape,actual,tags)
    faces=gpu(body.faces,torch.int32)
    # The float32 detector is scale dependent for co-planar source triangles.
    # Require zero crossings at export scale and identical raw pixel-space
    # candidates on wholly untouched faces, with no new pair allowed.
    if len(detect(k,gpu(body.vertices*scale)[None].contiguous(),faces)):
        raise ValueError("Intersection at export scale")
    def pairs(m):
        h=detect(k,gpu(m.vertices)[None].contiguous(),gpu(m.faces,torch.int32))
        return {tuple(sorted(row)) for row in h[:,1:].cpu().tolist()}
    before=pairs(parent)
    if pairs(body)!=before:raise ValueError("Changed pixel-space candidates")
    for pair in before:
        ids=parent.faces[list(pair)]
        if not np.array_equal(parent.vertices[ids],body.vertices[ids]):
            raise ValueError("Pixel-space candidates touch changed vertices")
    record=dict(source=sha(src/"walk.glb"),version=src.parent.name,beams=4,raw_pixel_candidates=len(before),
        changed=int(np.sum(np.any(body.vertices[:len(tags)]!=parent.vertices,1))),
        vertices=len(labels)-len(tags),added_faces=len(body.faces)-len(parent.faces))
    return body,skin,shape,points,labels,record