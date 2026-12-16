"""Preserve original UV islands up to a shared cut. Give the replacement its own cylindrical chart."""
from copy import deepcopy
import numpy as np
from scipy import ndimage as ndi

from refine_tail_ring import collar
from rig_gltf import read_glb,save_glb,accessor,TO_GLTF


def vacant(uv,faces,size,width,height,pad=8):
    # Conservative footprint of every old triangle, including bilinear filtering.
    t=uv[faces].astype(float)*(size-1)
    lo=np.floor(t.min(1)).astype(int)
    hi=np.floor(t.max(1)).astype(int)+2
    if lo.min()<0 or hi.max()>size:raise ValueError("Atlas repeats")
    mask=np.zeros((size+1,size+1),np.int32)
    a,b=lo.T
    c,d=hi.T
    for y,x,change in ((b,a,1),(d,c,1),(d,a,-1),(b,c,-1)):
        np.add.at(mask,(y,x),change)
    old=mask.cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32)[:-1,:-1]>0
    h,w=height+pad*2+1,width+pad*2+1
    free=~ndi.maximum_filter(old,(h,w),mode="constant",cval=1)
    if not free.any():raise ValueError("No unused area in the source atlas")
    y,x=np.unravel_index(free.argmax(),free.shape)
    return int(x-width//2),int(y-height//2)


def chart(ring,n,m,tri):
    """Split the longitudinal seam and assign each end triangle its own apex UV."""
    count=len(ring.fraction)
    arc=np.r_[ring.fraction,np.tile(np.arange(n)/n,m),0.]
    height=np.r_[np.zeros(count),np.repeat(np.arange(1,m+1)/(m+1),n),1.]
    x=arc[tri]
    x+=((np.ptp(x,axis=1)>.5)[:,None]&(x<.5))
    cap=tri[:,-1]==len(arc)-1
    x[cap,:2]=arc[tri[cap,:2]]
    x[cap,1]+=x[cap,1]<x[cap,0]
    x[cap,2]=x[cap,:2].mean(1)
    uv=np.stack([x,height[tri]],axis=2)
    if np.min(uv)<0 or np.max(uv)>1:raise ValueError("Chart seam unwrap failed")
    return uv


def remap(f,ring,original,uv,weld,patch,n,m,rect,size):
    if not np.array_equal(weld[original],f):raise ValueError("Triangle order mismatch")
    old,whole,recipe=collar(f,ring)
    q,j,h=recipe.reshape(-1,3).T
    # q, j and h index one original face, including its side of any texture seam.
    ia=original[q,j]
    ib=original[q,h]
    u=np.zeros(len(q))
    cut=ia!=ib
    u[cut]=ring.weight[old[len(whole):].ravel()[cut]-len(ring.old),0]
    collar_uv=(uv[ia]*(1.-u[:,None])+uv[ib]*u[:,None]).reshape(-1,3,2)
    x,y,width,height=rect
    local=(chart(ring,n,m,patch)*[width,height]+[x,y])/(size-1)
    all_uv=np.concatenate([uv[original[whole]],collar_uv,local])
    faces=np.vstack([old,patch+len(ring.old)])
    items=np.column_stack([faces.ravel(),all_uv.reshape(-1,2).astype(np.float32)])
    labels,indices=np.unique(items,axis=0,return_inverse=True)
    split=labels[:,0].astype(int)
    tri=indices.reshape(-1,3)
    if not np.array_equal(split[tri],faces):raise ValueError("Invalid new UV indices")
    return split,tri,labels[:,1:]


def put(tree,data,values):
    """All skin, clip, material and time streams outside the mesh are byte-preserved."""
    blocks={}
    for i,x in values.items():
        prev=accessor(tree,data,i)
        v=np.asarray(x,dtype=prev.dtype)
        if v.ndim!=2 or v.shape[1]!=prev.shape[1] or not np.isfinite(v).all():
            raise ValueError("Unexpected accessor dimensions")
        if np.issubdtype(prev.dtype,np.integer) and not np.array_equal(v,x):
            raise ValueError("Index overflow")
        attr=tree["accessors"][i]
        j=attr["bufferView"]
        if (j in blocks or attr.get("byteOffset",0) or "byteStride" in tree["bufferViews"][j] or
                sum(a["bufferView"]==j for a in tree["accessors"])!=1):
            raise ValueError("Expected unshared arrays")
        attr["count"]=len(v)
        if "min" in attr:attr.update(min=v.min(0).tolist(),max=v.max(0).tolist())
        blocks[j]=v.tobytes()
    binary=bytearray()
    for i,view in enumerate(tree["bufferViews"]):
        pos=view.get("byteOffset",0)
        chunk=blocks[i] if i in blocks else data[pos:pos+view["byteLength"]]
        view.update(byteOffset=len(binary),byteLength=len(chunk))
        binary.extend(chunk)
        binary.extend(bytes((-len(binary))%4))
    return binary


def encode(src,target,mesh,skin,shape,split,tri,uv,scale,*,material=None):
    tree,data=read_glb(src)
    original=deepcopy(tree)
    item,=tree["meshes"]
    part,=item["primitives"]
    normals=mesh.vertex_normals[split]@TO_GLTF.T
    base=mesh.vertices[split]@TO_GLTF.T*scale
    streams=dict(POSITION=base,NORMAL=normals,TEXCOORD_0=uv,JOINTS_0=np.where(skin.weights[split]>0.,skin.ids[split],0),
                 WEIGHTS_0=skin.weights[split])
    if material is not None:
        if material.shape!=uv.shape:raise ValueError("Check second texture coordinates")
        streams["TEXCOORD_1"]=material
    if set(streams)!=set(part["attributes"]):raise ValueError("Check surface attributes")
    values={part["indices"]:tri.reshape(-1,1)}
    values.update({slot:streams[key] for key,slot in part["attributes"].items()})
    for target_slot,q in zip(part["targets"],shape,strict=True):
        changed=mesh.copy()
        changed.vertices=mesh.vertices+q
        values[target_slot["POSITION"]]=q[split]@TO_GLTF.T*scale
        values[target_slot["NORMAL"]]=changed.vertex_normals[split]@TO_GLTF.T-normals
    out=put(tree,data,values)
    for i in range(len(original["accessors"])):
        if i not in values and not np.array_equal(accessor(original,data,i),accessor(tree,out,i)):
            raise ValueError("Changed a skeleton or animation channel")
    save_glb(tree,out,target)