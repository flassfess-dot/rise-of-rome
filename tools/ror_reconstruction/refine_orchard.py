"""Reconstruct the basket contents as closed volumes and attach them to the rigid joint."""
from dataclasses import replace

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import trimesh

from rig_gltf import read_mesh
from refine_cart_views import project,gpu,Kernels
import torch

def basis(s):
    c=s.tips[-1]
    z=s.joints[-1]-c
    z/=np.linalg.norm(z)
    y=np.cross(z,[1.,0.,0.])
    y/=np.linalg.norm(y)
    return c,np.stack((np.cross(y,z),y,z),axis=-1)

def image_grid(org,line,rgb,diff,height):
    t=(height-org[:,2])/line[:,2].clip(min=.15)
    pts=(org+line*t[:,None])[:,:2]
    selected=(t>=0)&(line[:,2]>.25)&(np.hypot(*pts.T)<20)
    j,h=((pts[selected]+20)*2).astype(int).T
    def grid(v):
        a=np.zeros((80,80)+v.shape[1:],float)
        np.add.at(a,(h,j),v[selected])
        return ndi.gaussian_filter(a,(1.6,1.6)+(0,)*(v.ndim-1))
    cnt=grid(np.ones(len(diff)))
    ratio=grid((diff>6)*1.)/cnt.clip(.00001)
    image=grid(rgb)/cnt[:,:,None].clip(.0001)
    return image,ratio,cnt


def centers(org,line,rgb,diff):
    image,ratio,cnt=image_grid(org,line,rgb,diff,-8.)
    y,x=(np.indices((80,80))+.5)*.5-20.
    radius=np.hypot(x,y)
    strength=image[:,:,0]*.78-image[:,:,1]*.39-image[:,:,2]*.16
    strength=ndi.gaussian_filter(strength,2.1)*np.minimum(cnt/4.,1.)*np.minimum(ratio/.72,1.)
    pick=(radius<14.)&(strength>=ndi.maximum_filter(strength,14))
    i,j=np.where(pick)
    return np.c_[x[i,j],y[i,j],strength[i,j]]


def placement(peaks):
    # The upper glints are not object centroids. Use them only to locate
    # a group, relax towards the four wider lobes in the basket-frame image.
    if len(peaks)!=4 or not np.isfinite(peaks).all():raise ValueError("Check load cues")
    group=np.array([[-6.9,-6.5],[5.3,-7.2],[-7.,6.1],[4.5,8.]])
    dist,ids=cKDTree(peaks[:,:2]).query(group)
    if dist.max()>5. or len(set(ids))!=4:raise ValueError("Unexpected load arrangement")
    return .79*group+.21*peaks[ids,:2]


def settle(v,f,xy,r=5.29,gap=.085):
    mesh=trimesh.Trimesh(v,f,process=False)
    if not mesh.is_volume:raise ValueError("Open basket")
    if cKDTree(xy).query(xy,k=2)[0][:,1].min()<2*r+gap:raise ValueError("Fruit overlap")
    hi=np.full(len(xy),-10.5)
    lo=np.full(len(xy),-15.)
    def distance(z):
        return trimesh.proximity.closest_point_naive(mesh,np.c_[xy,z])[1]
    if distance(hi).min()<r+gap or distance(lo).max()>r+gap:raise ValueError("Check basket depth")
    for _ in range(13):
        mid=(lo+hi)*.5
        inside=distance(mid)>=r+gap
        hi[inside]=mid[inside]
        lo[~inside]=mid[~inside]
    return np.c_[xy,hi],distance(hi)-r


def fruit(i,centre,r):
    # Split the UV only at the bottom, away from exposed flesh. Equal
    # longitude spacing on a ring preserves one vertex at each geometric pole.
    sectors=20
    latitudes=12
    a=np.arange(sectors)*2*np.pi/sectors
    theta=(np.arange(1,latitudes)*np.pi/latitudes)[:,None]
    xy=np.stack((np.cos(a),np.sin(a)),1)
    rings=np.sin(theta)[:,:,None]*xy[None]
    height=np.broadcast_to(np.cos(theta),rings.shape[:2])
    v=np.vstack(([0.,0.,.90],np.c_[rings.reshape(-1,2),height.ravel()],[0.,0.,-1.]))
    radial=(theta/np.pi)[:,:,None]*xy[None]
    uv=np.vstack(([0.,0.],radial.reshape(-1,2),xy))
    split=np.minimum(np.arange(len(uv)),len(v)-1)
    def row(j):return 1+j*sectors+np.arange(sectors)
    first=row(0)
    tris=[np.c_[np.zeros_like(first),first,np.roll(first,-1)]]
    for j in range(latitudes-2):
        a,b=row(j),row(j+1)
        tris.extend([np.c_[a,b,np.roll(a,-1)],np.c_[np.roll(a,-1),b,np.roll(b,-1)]])
    last=row(latitudes-2)
    tris.append(np.c_[last,row(latitudes-1),np.roll(last,-1)])
    tri=np.vstack(tris)
    test=trimesh.Trimesh(v,split[tri],process=False)
    if not test.is_volume or test.euler_number!=2:raise ValueError("Check fruit topology")
    return centre+v*r,split,tri,uv*53.+[1088.,64.+128.*i]


def assemble(src,s,mesh,pack,ii,fit,peaks=None):
    v,_,tri,uv,rgb=read_mesh(src/"walk.glb")
    dist,split=cKDTree(pack["base"]).query(v/pack["scale"])
    if dist.max()>.0002 or not np.array_equal(split[tri],mesh.faces) or rgb.shape!=(1024,1024,3):
        raise ValueError("Check source UV topology")
    tri=tri.astype(int)
    uv=uv.astype(float)*1023.
    q=fit["q"].copy()
    pts=fit["points"].copy()
    joint=s.names.index("Basket.Shell")
    rigid=q[:,ii[0]:ii[0]+1]
    if not (np.array_equal(q[:,ii],np.broadcast_to(rigid,q[:,ii].shape))
            and np.linalg.norm(rigid,axis=2).max()<=.101):raise ValueError("Flexible basket")
    c,ax=basis(s)
    vv,ff=mesh.vertices.copy(),mesh.faces.copy()
    meta=dict(cargo_vertices=[])
    side=1024
    if peaks is not None:
        side=1152
        keep=np.isin(ff,ii).all(1)
        r=5.29
        coords,gaps=settle((vv[ii]-c)@ax,np.searchsorted(ii,ff[keep]),placement(peaks),r)
        meta.update(centres=coords.tolist(),min_clearance=gaps.tolist(),radius=r,peaks=peaks.tolist())
        for i,origin in enumerate(coords):
            item,idx,f,chart=fruit(i,origin,r)
            meta["cargo_vertices"].append(len(item))
            tri=np.vstack((tri,f+len(split)))
            uv=np.vstack((uv,chart))
            split=np.r_[split,idx+len(vv)]
            ff=np.vstack((ff,idx[f]+len(vv)))
            vv=np.vstack((vv,item@ax.T+c))
        n=len(vv)-len(mesh.vertices)
        s=replace(s,ids=np.vstack((s.ids,np.tile([joint,0,0,0],(n,1)).astype(s.ids.dtype))),
                  weights=np.vstack((s.weights,np.tile([1.,0.,0.,0.],(n,1)).astype(s.weights.dtype))))
        loc=vv[None,-n:]+rigid-s.joints[joint]
        positions=loc@s.world[:,joint].transpose(0,2,1)+s.pos[:,joint,None]
        pts=np.concatenate((pts,positions.astype(pts.dtype)),axis=1)
        q=np.concatenate((q,np.repeat(rigid,n,axis=1)),axis=1)
    uv=(uv/(side-1)).astype('f')
    if not np.array_equal(split[tri],ff) or uv.min()<0 or uv.max()>1:raise ValueError("Check UV")
    output=trimesh.Trimesh(vv,ff,process=False)
    if not output.is_volume:raise ValueError("Invalid closed components")
    chart=dict(split=split,tri=tri,uv=uv,f=ff,side=side)
    return output,s,dict(pack,base=vv,points=pts,shape=q),chart,meta

def field(k,m,points,source,empty,cam,sk):
    c,ax=basis(sk)
    source=np.asarray(source)
    empty=np.asarray(empty)
    r=sk.world[:,-1]
    center=(r@(c-sk.joints[-1]))+sk.pos[:,-1]
    w=cam[None,:,:,:3]@(r@ax)[:,None]
    o=(center@cam[:,:,:3].transpose(0,2,1)).transpose(1,0,2)+cam[None,:,:,3]
    assert np.allclose(w.transpose(0,1,3,2)@w,np.eye(3),atol=.00001)
    width=source.shape[2]
    buf=[]
    f=gpu(m.faces,torch.int32)
    cameras=gpu(cam)
    for t in range(0,len(points),3):
        _,z=project(k,gpu(points[t:t+3]),f,cameras,width)
        buf.append(z.cpu().numpy().view(np.float32)-2048.)
    depth=np.vstack(buf)
    # Project an envelope of the open part of the basket.
    values=np.arange(width)
    x=values[None,None,None,:]-o[:,:,0,None,None]
    y=values[None,None,:,None]-o[:,:,1,None,None]
    valid=(x*x+y*y<24**2)&(depth<o[:,:,2,None,None]+22.)&(depth>o[:,:,2,None,None]-25.)
    t,d,b,a=np.where(valid)
    matrices=w[t,d]
    delta=np.c_[a,b,depth[t,d,b,a]]-o[t,d]
    org=(delta[:,None,:]@matrices)[:,0]
    line=matrices[:,2,:]
    # Remove rays which cannot pass through an ellipsoid inside the rim.
    h=org/[19.,19.,8.]
    h[:,2]+=.53
    u=line/[19.,19.,8.]
    t0=np.maximum(0,-(h*u).sum(1)/(u*u).sum(1))
    use=((h+u*t0[:,None])**2).sum(1)<1.17
    i,j,y,x=t[use],d[use],b[use],a[use]
    first=source[i,j,y,x,:3].astype(float)
    ref=empty[i,j,y,x,:3].astype(float)
    return dict(org=org[use].astype('f'),line=line[use].astype('f'),t=i,d=j,y=y,x=x,
                rgb=first.astype('f'),original=ref.astype('f'))