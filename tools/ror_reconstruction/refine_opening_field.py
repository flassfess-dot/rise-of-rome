"""Identify persistent background regions and intersect their rays with a local cart volume."""
import sys

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
import torch
import trimesh

from refine_contours import gpu
from refine_source import ROOT


def backend():
    try:
        import manifold3d
    except ModuleNotFoundError:
        sys.path.insert(0,str(ROOT/"lib"/"manifold"))
        try:
            import manifold3d
        finally:
            sys.path.pop(0)
    return manifold3d


def solid(v,f,start=0):
    md=backend()
    obj=md.Manifold(md.Mesh64(np.array(v,np.float64,order="C"),np.array(f,np.uint64,order="C"),
                              face_id=np.arange(start,start+len(f),dtype=np.uint64)))
    if obj.status()!=md.Error.NoError:raise ValueError(obj.status())
    return obj


def observations(seq,mesh,points,k):
    """Count excess projected pixels separately for every view, at the registered centres."""
    orbit=seq.orbit
    s=orbit.canvas_size
    cams=np.stack([orbit.basis(d,30) for d in range(32)])
    if points.shape!=(seq.period,len(mesh.vertices),3):raise ValueError("Incomplete motion")
    n=len(mesh.vertices)
    proj=gpu(np.stack([np.column_stack([a,[*orbit.anchor,0]]) for a in cams]))
    faces=gpu(mesh.faces,torch.int32)
    uv=torch.empty((32,n,3),device="cuda")
    z=torch.empty((32,s,s),dtype=torch.int32,device="cuda")
    excess=torch.zeros_like(z)
    for p,frame in enumerate(points):
        z.zero_()
        k.call("project",n,32,1,gpu(frame),proj,uv,n)
        k.call("depth",len(faces),32,1,uv,faces,z,n,len(faces),s)
        excess+=(z>0)&(gpu(seq.masks(p))<=127)
    return cams,excess.cpu().numpy()


def grid_motion(v,points):
    """Map rest coordinates to the average pose, excluding the moving rims."""
    mean=points.mean(0)
    step=1.5
    axes=[np.arange(l-2*step,h+2.01*step,step) for l,h in zip([-54,-12,32],[54,108,149])]
    xyz=np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1)
    sample=xyz[::2,::2,::2]
    valid=(np.abs(v[:,0])<50.)&(np.linalg.norm(mean-v,axis=1)<12.)
    if valid.sum()<16:raise ValueError("No stable cart volume")
    ds,ids=cKDTree(v[valid]).query(sample,k=16)
    a=1./(4.+ds**2)**2
    offset=((mean-v)[valid][ids]*a[...,None]).sum(-2)/a.sum(-1,keepdims=True)
    return xyz,offset,step


def rays(xyz,offset,cam,masks,headings,minimum,anchor):
    """Signed distance to the union of the selected multi-view background rays."""
    uvw=np.indices(xyz.shape[:3]).reshape(3,-1)/2.
    motion=np.stack([ndi.map_coordinates(offset[...,i],uvw,order=1,mode="nearest") for i in range(3)],axis=1)
    surface=xyz.reshape(-1,3)+motion
    field=np.full(len(surface),-999.)
    evidence=[]
    for d,x,y in headings:
        lab,_=ndi.label(masks[d]>=minimum)
        k=lab[y,x]
        if not k:raise ValueError(f"No persistent opening at {(d,x,y)}")
        selected=lab==k
        if not 8<=selected.sum()<=400:raise ValueError("Unexpected silhouette component")
        evidence.append(dict(view=d,x=x,y=y,pixels=int(selected.sum()),samples=int(masks[d][selected].sum())))
        Y=ndi.distance_transform_edt(selected)-ndi.distance_transform_edt(~selected)
        uv=surface@cam[d,:2].T+anchor
        np.maximum(field,ndi.map_coordinates(Y,uv.T[::-1],order=1,mode="nearest"),out=field)
    return field.reshape(xyz.shape[:3]),evidence


def cutter(field,xyz,step,limit,sig,count,start):
    import fast_simplification as fs
    z=ndi.gaussian_filter(field,sig/step)-limit
    low,high=np.array([-51,12,39]),np.array([51,105,109])
    edges=np.minimum(xyz-low,high-xyz).min(-1)
    z=np.minimum(z,edges-.1)
    z=ndi.gaussian_filter(z,.4)
    vert,face,_,_=marching_cubes(z,level=0.,gradient_direction="ascent",allow_degenerate=False)
    vert=vert*step+xyz[0,0,0]
    a=trimesh.Trimesh(vert,face,process=False)
    if a.volume<0:a.invert()
    if len(face)>count:
        vert,face=fs.simplify(np.array(a.vertices),np.array(a.faces,np.int32),target_count=count)
        a=trimesh.Trimesh(vert,face,process=False)
    if not a.is_volume:raise ValueError("Invalid cavity shape")
    return solid(a.vertices,a.faces,start)


def carve(base,grid,cameras,extra,anchor,region):
    xyz,offset,step=grid
    field,evidence=rays(xyz,offset,cameras,extra,region["seeds"],28,anchor)
    original=solid(base.vertices,base.faces)
    tool=cutter(field,xyz,step,region["level"],region["blur"],region["faces"],len(base.faces))
    result=original-tool
    if result.status()!=backend().Error.NoError or not 0<original.volume()-result.volume()<.03*original.volume():
        raise ValueError("Unexpected volume change")
    mesh=result.to_mesh64()
    return (np.array(mesh.vert_properties[:,:3]),np.array(mesh.tri_verts,dtype=np.int64),
            np.array(mesh.face_id,dtype=np.int64),dict(settings=region,anchors=evidence,
                removed_volume=float(original.volume()-result.volume())))