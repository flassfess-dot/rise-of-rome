"""Subdivide edges with a reproducible subpixel midpoint under the existing skin."""
from dataclasses import replace
import numpy as np
import torch
import trimesh

from refine_contact import detect
from refine_contours import Kernels,gpu
from refine_subframe import affine


def triangles(vertices,faces,mid):
    """Split only marked edges, preserving winding and choosing the shorter diagonal."""
    count=(mid>=0).sum(1)
    out=[faces[count==0]]
    idx=np.arange(len(faces))
    for k in (1,2,3):
        ii=idx[count==k]
        if not len(ii):continue
        # Rotate so edge AB is the only one, or AB and BC the only two.
        offset=(mid[ii]>=0).argmax(1) if k==1 else (mid[ii]<0).argmax(1)+1
        slots=(offset[:,None]+np.arange(3))%3
        a,b,c=np.take_along_axis(faces[ii],slots,axis=1).T
        x,y,z=np.take_along_axis(mid[ii],slots,axis=1).T
        def add(*parts):out.append(np.column_stack(parts))
        if k==1:
            add(a,x,c)
            add(x,b,c)
        elif k==2:
            add(x,b,y)
            left=np.linalg.norm(vertices[x]-vertices[c],axis=1)<np.linalg.norm(vertices[a]-vertices[y],axis=1)
            add(a,x,np.where(left,c,y))
            add(np.where(left,x,a),y,c)
        else:
            add(a,x,z)
            add(x,b,y)
            add(z,y,c)
            add(x,y,z)
    return np.vstack(out)


def edge_ids(faces,pairs,n):
    if len(pairs)==0:return np.full(faces.shape,-1,dtype=np.int64)
    code=pairs[:,0]*n+pairs[:,1]
    ids=code.argsort()
    edges=np.stack([faces,faces[:,[1,2,0]]],axis=-1)
    flat=edges.min(-1)*n+edges.max(-1)
    order=np.searchsorted(code[ids],flat)
    mid=ids[order.clip(max=len(ids)-1)]
    return np.where(code[mid]==flat,mid+n,-1)


def insert(mesh,skin,pairs,ids,weights):
    n=len(mesh.vertices)
    v=np.vstack([mesh.vertices,mesh.vertices[pairs].mean(1)])
    f=triangles(v,mesh.faces,edge_ids(mesh.faces,pairs,n))
    out=trimesh.Trimesh(v,f,process=False)
    if not out.is_volume or out.euler_number!=mesh.euler_number or not np.isclose(out.area,mesh.area):
        raise ValueError("Invalid local triangulation")
    return out,replace(skin,ids=np.vstack([skin.ids,ids]),weights=np.vstack([skin.weights,weights]))


def midpoint_weights(mesh,skin,pairs):
    """Use up to four original influences and solve for nonnegative normalised weights."""
    n=len(mesh.vertices)
    dense=np.zeros((n,len(skin.joints)))
    np.add.at(dense,(np.arange(n)[:,None],skin.ids),skin.weights)
    total=skin.points(mesh.vertices)
    result=[]
    for start in range(0,len(pairs),1800):
        edge=pairs[start:start+1800]
        a,b=edge.T
        initial=(dense[a]+dense[b])*.5
        ids=np.argpartition(-initial,3,axis=1)[:,:4]
        old=np.take_along_axis(initial,ids,1)
        old/=old.sum(1,keepdims=True)
        mid=(mesh.vertices[a]+mesh.vertices[b])*.5
        target=(total[:,a]+total[:,b])*.5
        local=mid[:,None]-skin.joints[ids]
        estimates=(skin.world[:,ids]@local[None,:,:,:,None])[...,0]+skin.pos[:,ids]
        d=estimates-target[:,:,None]
        g=np.einsum("teic,tejc->eij",d,d)
        reg=.006*len(total)
        active=old>0
        for _ in range(4):
            mat=g+np.eye(4)[None]*reg
            mat*=active[:,None,:]&active[:,:,None]
            mat+=np.eye(4)[None]*(~active)[:,None,:]
            rhs=np.stack([reg*old*active,active],2)
            sol=np.linalg.solve(mat,rhs)
            u,v=sol[:,:,0],sol[:,:,1]
            w=u+v*((1.-u.sum(1))/v.sum(1))[:,None]
            if w.min()>=-1.e-10:break
            active[np.arange(len(edge)),w.argmin(1)]&=w.min(1)>=-1.e-10
        w=w.clip(0.)
        w/=w.sum(1,keepdims=True)
        err=np.linalg.norm((w[None,:,:,None]*d).sum(2),axis=-1).max(0)
        result.append((np.where(w>0,ids,0),w,err))
    return [np.concatenate(a) for a in zip(*result)]


@torch.no_grad()
def subdivide(mesh,skin,tick,length=1.28,tolerance=.07,locked=None,rest_scale=None):
    if not length>0 or not 0<tolerance<=.1:raise ValueError("Invalid distance limit")
    pairs=np.sort(np.asarray(mesh.edges_unique)[mesh.edges_unique_length>=length],axis=1)
    if locked is not None:pairs=pairs[~np.isin(pairs,locked).any(1)]
    if not len(pairs):raise ValueError("No edges long enough to split")
    ids,w,err=midpoint_weights(mesh,skin,pairs)
    keep=err<=tolerance
    tick(("eligible",len(mesh.vertices),len(pairs),int(keep.sum()),np.quantile(err,[.25,.5,.75])))
    n=len(mesh.vertices)
    k=Kernels()
    for attempt in range(10):
        if not keep.any():raise ValueError("No safe edges")
        out,rig=insert(mesh,skin,pairs[keep],ids[keep],w[keep])
        field=affine(rig,16)
        v=gpu(out.vertices)
        xyz=(field[...,:3]@v[None,:,:,None])[...,0]+field[...,3]
        f=gpu(out.faces,torch.int32)
        bad=torch.zeros(len(v),device=v.device,dtype=torch.bool)
        for start in range(0,len(xyz),96):
            hits=detect(k,xyz[start:start+96].contiguous(),f)
            if len(hits):
                bad[f[hits[:,1:]].long().flatten()]=True
        if rest_scale is not None:
            # Write_split rounds to float32 *after* scaling to metres. The same
            # coplanar edge can lie on different sides after that conversion.
            if not np.isfinite(rest_scale) or rest_scale<=0:raise ValueError("Invalid bind scale")
            rest=detect(k,gpu(out.vertices*rest_scale)[None],f)
            if len(rest):
                bad[f[rest[:,1:]].long().flatten()]=True
                tick(("bind contacts",attempt,len(rest)))
        a,b=gpu(pairs[keep],torch.long).T
        gap=(xyz[:,n:]-(xyz[:,a]+xyz[:,b])*.5).norm(dim=2).amax(0)
        bad[n:]|=gap>tolerance
        update=bad[n:].cpu().numpy()
        tick(("refine",attempt,len(v),len(f),int(update.sum()),float(gap.max())))
        if not update.any():
            if bad.any():raise ValueError("Source mesh is not clean")
            return out,rig,pairs[keep],dict(original=n,inserted=int(keep.sum()),length=length,
                tolerance=tolerance,maximum_px=float(gap.max()),samples=len(xyz))
        keep[keep]=~update
        del field,xyz
    raise ValueError("Unstable edges")


def split_uv(out,pairs,weld,faces,uv):
    """Add one midpoint per UV edge and map both sides of any seam to one body vertex."""
    n=len(out.vertices)-len(pairs)
    mid=edge_ids(weld[faces],pairs,n)
    mask=mid>=0
    endpoints=np.stack([faces,faces[:,[1,2,0]]],axis=-1)[mask]
    ends,first,index=np.unique(np.sort(endpoints,axis=1),axis=0,return_index=True,return_inverse=True)
    full=np.r_[weld,mid[mask][first]]
    mid[mask]=len(weld)+index.ravel()
    f=triangles(out.vertices[full],faces,mid)
    def canonical(t):
        values=np.take_along_axis(t,(t.argmin(1)[:,None]+np.arange(3))%3,axis=1)
        return values[np.lexsort(values.T)]
    if not np.array_equal(canonical(full[f]),canonical(out.faces)):
        raise ValueError("UV triangulation mismatch")
    return full,f,np.vstack([uv,uv[ends].mean(1)])


def write_split(src,dest,scale,out,rig,pairs,swaps=None,contraction=None):
    from scipy.spatial import cKDTree
    from rig_gltf import TO_GLTF,TYPES,accessor,read_glb,save_glb
    tree,raw=read_glb(src)
    mesh,=tree["meshes"]
    part,=mesh["primitives"]
    a=part["attributes"]
    if set(a)!={"POSITION","TEXCOORD_0","NORMAL","JOINTS_0","WEIGHTS_0"} or "targets" in part:
        raise ValueError("Unsupported skinned vertex attributes")
    old=accessor(tree,raw,a["POSITION"])@TO_GLTF/scale
    faces=accessor(tree,raw,part["indices"]).reshape(-1,3).astype(np.int64)
    original_uv=accessor(tree,raw,a["TEXCOORD_0"])
    n=len(out.vertices)-(len(pairs) if pairs is not None else 0)
    dist,weld=cKDTree(out.vertices[:n]).query(old)
    if contraction is not None:
        from refine_contract import chart
        if pairs is not None:raise ValueError("Cannot split and contract in a single UV pass")
        full,f,uv=chart(*contraction,out,old,faces,original_uv,swaps)
    elif pairs is None:
        # A removal pass only drops complete shells. Preserve all UV duplicates.
        keep=dist<=.0004
        if not keep.any() or len(np.unique(weld[keep]))!=n or keep.all():raise ValueError("Invalid subset")
        if (keep[faces].any(1)!=keep[faces].all(1)).any():raise ValueError("Split through an existing shell")
        full=weld[keep]
        f=(keep.cumsum()-1)[faces[keep[faces[:,0]]]]
        uv=original_uv[keep]
        if swaps:
            from refine_relax import turn_uv
            f=turn_uv(f,uv,full,swaps)
        if len(f)!=len(out.faces):raise ValueError("Missing surface")
    else:
        if dist.max()>.0004 or len(np.unique(weld))!=n:raise ValueError("Vertex mismatch")
        full,f,uv=split_uv(out,pairs,weld,faces,original_uv)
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
    binary=bytearray()
    for i,view in enumerate(tree["bufferViews"]):
        start=view.get("byteOffset",0)
        data=patches[i] if i in patches else raw[start:start+view["byteLength"]]
        view.update(byteOffset=len(binary),byteLength=len(data))
        binary.extend(data)
        binary.extend(bytes((-len(binary))%4))
    save_glb(tree,binary,dest)