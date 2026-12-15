"""Preserve skin weights, blend shape tracks and topology across local openings."""
from dataclasses import replace
import numpy as np
from scipy.spatial import cKDTree
import trimesh


def interpolate(mesh,skin,shape,V,F,source):
    from trimesh.triangles import points_to_barycentric
    # Return an unchanged rig for vertices outside the newly cut faces.
    dist,ids=cKDTree(mesh.vertices).query(V)
    new=np.flatnonzero(dist>1.e-6)
    where=np.full(len(V),-1)
    old=source<len(mesh.faces)
    where[F[old]]=source[old][:,None]
    edge=where[new]>=0
    tri=mesh.faces[where[new[edge]]]
    alpha=points_to_barycentric(mesh.vertices[tri],V[new[edge]],method="cross")
    if np.min(alpha)<-1.e-4:raise ValueError(f"Outside old triangle {np.min(alpha)}")
    dist2,lookup=cKDTree(mesh.vertices).query(V[new],k=10)
    factor=1./(1.+dist2**2)**2
    factor/=factor.sum(1,keepdims=True)
    lookup[edge,:3]=tri
    factor[edge]=0.
    factor[edge,:3]=alpha.clip(0.)
    dense=np.zeros((len(mesh.vertices),len(skin.names)))
    np.add.at(dense,(np.arange(len(mesh.vertices))[:,None],skin.ids),skin.weights)
    blend=np.einsum("nk,nki->ni",factor,dense[lookup])
    use=np.argsort(-blend,axis=1)[:,:4]
    prior=np.take_along_axis(blend,use,1)
    prior/=prior.sum(1,keepdims=True)
    pos=V[new]
    rel=pos[:,None]-skin.joints[use]
    estimate=(skin.world[:,use]@rel[None,:,:,:,None])[...,0]+skin.pos[:,use]
    total=skin.points(mesh.vertices)-mesh.vertices
    target=pos[None]+np.einsum("nk,tnki->tni",factor,total[:,lookup])
    gap=estimate-target[:,:,None]
    g=np.einsum("tnic,tnjc->nij",gap,gap)
    reg=.00025*len(skin.pos)
    active=prior>0
    for _ in range(4):
        mat=g+np.eye(4)[None]*reg
        mat*=active[:,None,:]&active[:,:,None]
        mat+=np.eye(4)[None]*(~active)[:,None,:]
        rhs=np.stack([reg*prior*active,active],2)
        sol=np.linalg.solve(mat,rhs)
        a,b=sol[:,:,0],sol[:,:,1]
        w=a+b*((1.-a.sum(1))/b.sum(1))[:,None]
        if w.min()>=-1.e-10:break
        active[np.arange(len(pos)),w.argmin(1)]&=w.min(1)>=-1.e-10
    w=w.clip(0.)
    w/=w.sum(1,keepdims=True)
    bones=skin.ids[ids].copy()
    weights=skin.weights[ids].copy()
    bones[new]=np.where(w>0,use,0)
    weights[new]=w
    sh=shape[:,ids].copy()
    sh[:,new]=np.einsum("nk,tnki->tni",factor,shape[:,lookup])
    updated=replace(skin,weights=weights,ids=bones)
    return updated,sh,new,ids


def clean(vertices,faces,new,threshold=.52,width=.18):
    """Collapse only new points. Keep every surviving original vertex exactly."""
    v=vertices
    f=faces.copy()
    mutable=np.zeros(len(v),bool);mutable[new]=True
    good=np.ones(len(f),bool)
    ids=np.flatnonzero(mutable[f].any(1))
    adjacent={int(i):set() for i in np.unique(f[ids])}
    for t in np.flatnonzero(np.isin(f,list(adjacent)).any(1)):
        for i in f[t]:
            if i in adjacent:adjacent[i].add(t)
    def metrics(verts):
        a,b,c=np.moveaxis(verts,1,0)
        N=np.cross(b-a,c-a)
        n=np.linalg.norm(N,axis=1)
        edge=np.linalg.norm(np.roll(verts,1,axis=1)-verts,axis=2)
        return N,n,n/np.maximum(edge.max(1),1.e-7),edge
    def remove(i,j,critical):
        if not mutable[i] or not adjacent[i]:return False
        keep=adjacent[i]-adjacent[j]
        delete=adjacent[i]&adjacent[j]
        if len(delete)!=2 or not keep:return False
        common=set(f[list(adjacent[i])].ravel())&set(f[list(adjacent[j])].ravel())
        if len(common)!=4:return False
        row=np.array(list(keep))
        a=f[row]
        b=np.where(a==i,j,a)
        normal,size,h,_=metrics(v[a])
        other,w,h2,_=metrics(v[b])
        if np.any(h2<np.minimum(h*.8,.18)) or np.any(h2<.001):return False
        if np.any((normal*other).sum(1)<(.15 if critical else .5)*size*w):return False
        for t in delete:
            good[t]=False
            for k in f[t]:adjacent[k].discard(t)
        adjacent[j].update(keep)
        adjacent[i].clear()
        f[row]=b
        return True
    for _ in range(7):
        a=ids[good[ids]]
        N,n,h,edge=metrics(v[f[a]])
        rank=np.minimum(h/width,edge.min(1)/threshold)
        order=a[rank.argsort()[:int((rank<1.).sum())]]
        removed=0
        for t in order:
            if not good[t]:continue
            u=f[t]
            if not mutable[u].any():continue
            edges=[(np.linalg.norm(v[i]-v[j]),i,j)for i in u if mutable[i] for j in u if i!=j]
            short=sorted(edges)
            norm,area,height,_=metrics(v[f[t:t+1]])
            critical=height[0]<.04
            if short[0][0]>=threshold and height[0]>=width:continue
            maximum=2.4 if critical else (1.3 if height[0]<width else threshold)
            for length,i,j in short:
                if length>maximum:break
                if remove(i,j,critical):
                    removed+=1
                    break
        if not removed:break
    tri=np.flatnonzero(good)
    used,reverse=np.unique(f[good],return_inverse=True)
    return used,reverse.reshape(-1,3),tri


def restore_order(base,vertices,faces,source):
    """Reuse the original winding and vertex order for unchanged faces."""
    dist,weld=cKDTree(base.vertices).query(vertices)
    candidate=(source<len(base.faces))&(dist[faces].max(1)<1.e-6)
    i=np.flatnonzero(candidate)
    old=base.faces[source[i]]
    tri=weld[faces[i]]
    keep=np.all(np.sort(old,1)==np.sort(tri,1),axis=1)
    i=i[keep];old=old[keep]
    candidate.fill(False)
    candidate[i]=True
    start=np.argmax(weld[faces[i]]==old[:,:1],1)
    faces=faces.copy()
    faces[i]=np.take_along_axis(faces[i],(start[:,None]+np.arange(3))%3,axis=1)
    if not np.array_equal(weld[faces[i]],old):raise ValueError("Inverted parent face")
    order=np.argsort(np.where(candidate,source,len(base.faces)),kind="stable")
    return faces[order],source[order],int(len(i))


def relieve(mesh,skin,new,k,scale):
    """Correct small skinning contacts by moving only new vertices, keeping a signed clearance."""
    from refine_contact import detect
    from refine_contours import gpu
    from refine_impact import penetration
    from refine_subframe import affine
    import torch
    field=affine(skin,16)
    faces=gpu(mesh.faces,torch.int32)
    v=gpu(mesh.vertices)
    q=mesh.copy()
    F=mesh.faces
    changed=[]
    for i in range(6):
        xyz=(field[...,:3]@v[None,:,:,None])[...,0]+field[...,3]
        hits=detect(k,xyz.contiguous(),faces).cpu().numpy()
        if not len(hits):
            if len(detect(k,gpu(q.vertices*scale)[None],faces)):raise ValueError("Rest crossing")
            return q,changed
        pairs=np.unique(np.sort(hits[:,1:],axis=1),axis=0)
        if len(pairs)>40:raise ValueError("Too many contact pairs")
        ids=np.unique(F[pairs])
        fixed=~np.isin(ids,new)
        if fixed.all():raise ValueError("No movable contact vertices")
        W=field[:,ids].cpu().double()
        a=torch.tensor(np.array(q.vertices[ids]))
        base=torch.tensor(np.array(mesh.vertices[ids]))
        p=torch.tensor(np.searchsorted(ids,F[pairs]))
        delta=torch.zeros_like(a,requires_grad=True)
        optim=torch.optim.Adam([delta],lr=.006)
        for t in range(80):
            x=(W[...,:3]@(a+delta)[None,:,:,None])[...,0]+W[...,3]
            gap=penetration(x,p)
            if float(gap.detach().min())>.011:break
            penalty=(.024-gap).relu().square().sum()+.012*delta.square().sum()
            optim.zero_grad()
            penalty.backward()
            optim.step()
            with torch.no_grad():
                delta[fixed]=0.
                d=a+delta-base
                delta[:]=base-a+d*(.18/d.norm(dim=1,keepdim=True).clamp_min(.001)).clamp_max(1.)
        q.vertices[ids]=a.numpy()+delta.detach().numpy()
        v=gpu(q.vertices)
        changed.append(dict(contacts=len(hits),pairs=len(pairs),moved=int(np.sum(~fixed)),
                           step=float(np.linalg.norm(delta.detach().numpy(),axis=1).max())))
    raise ValueError("Persistent contacts at opening")


def patch(parent,skin,shape,V,F,source,settings):
    rig,sh,new,origin=interpolate(parent,skin,shape,V,F,source)
    used,fc,tri=clean(V,F,new,threshold=settings["edge"],width=settings["width"])
    v=V[used]
    f,original,count=restore_order(parent,v,fc,source[tri])
    active=np.isin(used,new)
    ids=origin[used].copy()
    ids[active]=-1
    return dict(v=v,faces=f[count:],original=original[:count],mapping=ids,
                bones=rig.ids[used],weights=rig.weights[used],shape=sh[:,used])


def merge(parent,skin,shape,parts):
    """Combine disjoint openings without recomputing the shared body or changing its UV order."""
    nv=len(parent.vertices)
    v=[parent.vertices.view(np.ndarray)]
    f=[]
    bones=[skin.ids]
    weights=[skin.weights]
    sh=[shape]
    valid=np.ones(len(parent.faces),bool)
    missing=np.zeros(nv,bool)
    cursor=nv
    for part in parts:
        mask=np.zeros(len(valid),bool)
        mask[part["original"]]=True
        if not (valid|mask).all():raise ValueError("Overlapping cavities")
        valid&=mask
        ids=part["mapping"].copy()
        added=ids<0
        missing|=~np.isin(np.arange(nv),ids[~added])
        ids[added]=cursor+np.arange(int(added.sum()))
        cursor+=int(added.sum())
        v.append(part["v"][added])
        f.append(ids[part["faces"]])
        bones.append(part["bones"][added])
        weights.append(part["weights"][added])
        sh.append(part["shape"][:,added])
    index=np.flatnonzero(valid)
    used,reverse=np.unique(np.vstack([parent.faces[index],*f]),return_inverse=True)
    if np.any(missing[used[used<nv]]):raise ValueError("Detached original surface")
    out=trimesh.Trimesh(np.vstack(v)[used],reverse.reshape(-1,3),process=False)
    if not (out.is_volume and out.body_count==parent.body_count and out.nondegenerate_faces().all()
            and out.unique_faces().all() and out.area_faces.min()>1.e-6):
        raise ValueError("Invalid merged solid")
    skeleton=replace(skin,weights=np.vstack(weights)[used],ids=np.vstack(bones)[used])
    return out,skeleton,np.concatenate(sh,axis=1)[:,used],index,used


def prepare(parent,skin,shape,curves,lock,kernel,scale,tick):
    from refine_guard_correct import guard
    from refine_impact import sweep
    import torch
    parts=[]
    records=[]
    for V,F,source,record in curves:
        item=patch(parent,skin,shape,V,F,source,record["settings"])
        record["new_vertices"]=int((item["mapping"]<0).sum())
        record["new_faces"]=len(item["faces"])
        record["removed_faces"]=len(parent.faces)-len(item["original"])
        tick(("patch",record))
        parts.append(item)
        records.append(record)
    mesh,rig,delta,index,used=merge(parent,skin,shape,parts)
    if not np.all(np.isin(lock,used)):raise ValueError("Locked vertices removed")
    frozen=np.searchsorted(used,lock)
    new=np.flatnonzero(used>=len(parent.vertices))
    if not np.array_equal(mesh.vertices[frozen],parent.vertices[lock]) or np.any(delta[:,frozen]):
        raise ValueError("Changed attachment")
    before=mesh.vertices.copy()
    mesh,shifts=relieve(mesh,rig,new,kernel,scale)
    torch.cuda.empty_cache()
    adjusted,points,bounds=guard(mesh,rig,delta,tick,gradual=True,locked=frozen)
    torch.cuda.empty_cache()
    hits=sweep(kernel,mesh,rig,adjusted,128)
    if len(hits):raise ValueError(f"{len(hits)} intersections in repaired motion")
    info=dict(regions=records,changes=shifts,maximum_px=float(np.linalg.norm(mesh.vertices-before,axis=1).max()),
              original_vertices=len(parent.vertices),vertices=len(mesh.vertices),new_vertices=len(new),
              original_faces=len(parent.faces),faces=len(mesh.faces),preserved=len(index),
              components=mesh.body_count,euler=int(mesh.euler_number),area_min=float(mesh.area_faces.min()),
              samples=len(points)*128,contacts=0)
    return mesh,rig,adjusted,points,bounds,index,used,frozen,info