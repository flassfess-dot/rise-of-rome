"""Preserve original triangle corners and add independent UV charts for the exposed walls."""
import numpy as np
from scipy.spatial import cKDTree

from rig_gltf import TO_GLTF,TYPES,read_glb,save_glb,read_mesh


def align(reference,faces,vertices):
    def order(a):
        return np.lexsort(np.sort(a,axis=1).T)
    target=order(reference)
    mapped=order(vertices[faces])
    if len(target)!=len(mapped):raise ValueError("Mismatched face count")
    result=faces[mapped].copy()
    offset=(vertices[result]==reference[target,:1]).argmax(1)
    result=np.take_along_axis(result,(offset[:,None]+np.arange(3))%3,axis=1)
    if not np.array_equal(vertices[result],reference[target]):raise ValueError("Triangle orientation changed")
    reverse=np.empty_like(target)
    reverse[target]=np.arange(len(target))
    return result[reverse]


def islands(v,faces):
    import xatlas
    unique,ids=np.unique(faces,return_inverse=True)
    pack=xatlas.PackOptions()
    pack.resolution=512
    pack.padding=4
    atlas=xatlas.Atlas()
    atlas.add_mesh(np.array(v[unique],np.float32),ids.reshape(-1,3).astype(np.uint32))
    atlas.generate(pack_options=pack)
    mapping,tri,uv=atlas[0]
    vertices=unique[mapping]
    f=align(faces,np.asarray(tri,np.int64),vertices)
    uv=uv.astype(float)
    if uv.min()<0. or uv.max()>1. or not np.isfinite(uv).all():raise ValueError("Bad wall UVs")
    a,b,c=np.moveaxis(uv[f],1,0)
    area=np.abs((b-a)[:,0]*(c-a)[:,1]-(b-a)[:,1]*(c-a)[:,0])
    if not np.all(area>1.e-13):raise ValueError("Collapsed wall UVs")
    return vertices,f,uv


def charts(parent,out,used,index,scale,src,extent):
    v,norm,f,uv,rgb=read_mesh(src)
    if rgb.shape!=(len(rgb),len(rgb),3):raise ValueError("Expected a square atlas")
    dist,weld=cKDTree(parent.vertices).query(v/scale)
    if dist.max()>.0004 or len(np.unique(weld))!=len(parent.vertices):raise ValueError("Incorrect source")
    if extent==0:
        if (not np.array_equal(parent.faces,out.faces) or not np.array_equal(used,np.arange(len(out.vertices)))
                or not np.array_equal(index,np.arange(len(out.faces)))):
            raise ValueError("Reusing the UVs requires identical topology")
        align(parent.faces,f,weld)
        return weld,f,uv,rgb
    old=align(parent.faces,f,weld)[index]
    verts,tri=np.unique(old,return_inverse=True)
    full=np.searchsorted(used,weld[verts])
    seam,extra,patch=islands(out.vertices,out.faces[len(index):])
    after=np.vstack([tri.reshape(-1,3),extra+len(verts)])
    total=np.concatenate([full,seam])
    if len(np.unique(total))!=len(out.vertices) or not np.array_equal(total[after],out.faces):
        raise ValueError("Broken UV seam")
    n=len(rgb)
    atlas=np.pad(rgb,[(0,extent),(0,extent),(0,0)],mode="edge")
    atlas[n:,n:]=[73,48,29]
    layout=np.vstack([uv[verts]*(n-1),n+5+patch*(extent-11)])/(len(atlas)-1)
    if np.max(np.abs(layout[after[:len(index)]]*(len(atlas)-1)-uv[old]*(n-1)))>.00015:
        raise ValueError("Original UV changed")
    return total,after,layout,atlas


def write(src,dest,parent,out,rig,shape,used,index,scale,extent=512):
    full,f,uv,tex=charts(parent,out,used,index,scale,src,extent)
    tree,raw=read_glb(src)
    part,=tree["meshes"][0]["primitives"]
    a=part["attributes"]
    patches={}
    def change(slot,values):
        entry=tree["accessors"][slot]
        i=entry["bufferView"]
        view=tree["bufferViews"][i]
        if (entry.get("byteOffset",0) or view.get("byteStride") or i in patches or
                sum(e["bufferView"]==i for e in tree["accessors"])!=1):
            raise ValueError("Requires separate contiguous attribute buffers")
        dtype=np.dtype(TYPES[entry["componentType"]])
        data=np.ascontiguousarray(values,dtype=dtype)
        if dtype.kind!="f" and not np.array_equal(data,values):raise ValueError("Index overflow")
        if not np.isfinite(data).all():raise ValueError("Nonfinite attribute")
        if "min" in entry:
            entry.update(min=data.min(0).tolist(),max=data.max(0).tolist())
        entry["count"]=len(data)
        patches[i]=data.tobytes()
    change(part["indices"],f.reshape(-1,1))
    change(a["POSITION"],out.vertices[full]@TO_GLTF.T*scale)
    change(a["TEXCOORD_0"],uv)
    change(a["NORMAL"],out.vertex_normals[full]@TO_GLTF.T)
    change(a["WEIGHTS_0"],rig.weights[full])
    change(a["JOINTS_0"],np.where(rig.weights[full]>0,rig.ids[full],0))
    for target,delta in zip(part["targets"],shape,strict=True):
        trial=out.copy()
        trial.vertices=out.vertices+delta
        change(target["POSITION"],delta[full]@TO_GLTF.T*scale)
        change(target["NORMAL"],(trial.vertex_normals[full]-out.vertex_normals[full])@TO_GLTF.T)
    from io import BytesIO
    from PIL import Image
    image,=tree["images"]
    stream=BytesIO()
    Image.fromarray(tex).save(stream,format="PNG")
    patches[image["bufferView"]]=stream.getvalue()
    binary=bytearray()
    for i,view in enumerate(tree["bufferViews"]):
        start=view.get("byteOffset",0)
        data=patches[i] if i in patches else raw[start:start+view["byteLength"]]
        view.update(byteOffset=len(binary),byteLength=len(data))
        binary.extend(data)
        binary.extend(bytes((-len(binary))%4))
    save_glb(tree,binary,dest)
    return len(tex)-extent


def fill_walls(texture,rays,original):
    """Continue sampled colour into unobserved chart borders using the nearest covered texel."""
    from scipy.ndimage import distance_transform_edt
    t=texture.copy()
    visible=(rays[:,0]>=original/(len(t)-1))&(rays[:,1]>=original/(len(t)-1))
    count=int(visible.sum())
    if not count:raise ValueError("No visible wall pixels")
    uv=(rays[visible,:2]*(len(t)-1)).floor().long().cpu().numpy()-original
    seen=np.zeros((len(t)-original,)*2,bool)
    for dx in (0,1):
        for dy in (0,1):seen[uv[:,1]+dy,uv[:,0]+dx]=True
    near=distance_transform_edt(~seen,return_distances=False,return_indices=True)
    tile=t[original:,original:]
    tile[:]=tile[tuple(near)]
    return t,dict(rays=count,observed=int(seen.sum()),side=len(tile))