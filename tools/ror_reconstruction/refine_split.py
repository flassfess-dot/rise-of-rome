"""Adapt the resolution of a closed skin without changing the skeleton or UV layout assumptions."""
from dataclasses import replace
import numpy as np
import trimesh
from refine_contours import edge_faces


def triangles(vertices,faces,edges,chosen):
    """Split each selected edge once and reuse the midpoint on both adjacent faces."""
    n=len(vertices)
    key=np.sort(edges[chosen,:2],axis=1)
    ids=np.argsort(key[:,0]*n+key[:,1])
    key=key[ids]
    table=key[:,0]*n+key[:,1]
    directed=np.stack((faces,np.roll(faces,-1,axis=1)),axis=2)
    query=directed.min(2)*n+directed.max(2)
    idx=np.searchsorted(np.r_[table,n*n],query)
    mid=np.where(np.r_[table,n*n][idx]==query,np.r_[ids+n,-1][idx],-1)
    count=(mid>=0).sum(1)
    groups=[faces[count==0]]
    center=vertices[edges[chosen,:2]].mean(1)
    v=np.vstack([vertices,center])
    for degree in (1,2,3):
        which=count==degree
        if not which.any():continue
        row=mid[which]
        # Rotate the triangle so ab is split and ca is unsplit when possible.
        start=((row>=0)&(np.roll(row,1,axis=1)<0)).argmax(1)
        order=(start[:,None]+np.arange(3))%3
        a,b,c=np.take_along_axis(faces[which],order,axis=1).T
        x,y,z=np.take_along_axis(row,order,axis=1).T
        def add(*triples):
            groups.extend(np.column_stack(t) for t in triples)
        if degree==1:
            add((a,x,c),(x,b,c))
        elif degree==2:
            add((x,b,y))
            short=np.linalg.norm(v[a]-v[y],axis=1)<np.linalg.norm(v[c]-v[x],axis=1)
            add((a[short],x[short],y[short]),(a[short],y[short],c[short]),
                (a[~short],x[~short],c[~short]),(x[~short],y[~short],c[~short]))
        else:
            add((a,x,z),(b,y,x),(c,z,y),(x,y,z))
    return v,np.vstack(groups)


def interpolate(skin,xyz,rest,links):
    """Approximate each midpoint over all poses with at most four existing influences."""
    ids=skin.ids[links].reshape(-1,8)
    weights=.5*skin.weights[links].reshape(-1,8)
    same=ids[:,:,None]==ids[:,None,:]
    merged=(same*weights[:,None,:]).sum(2)
    merged[np.tril(same,-1).any(2)]=0.
    idx=np.argsort(-merged,axis=1)[:,:4]
    ids=np.take_along_axis(ids,idx,axis=1)
    w=np.take_along_axis(merged,idx,axis=1)
    w/=w.sum(1,keepdims=True)
    mid=rest[links].mean(1)
    target=xyz[:,links].mean(2)
    delta=mid[:,None]-skin.joints[ids]
    posed=(skin.world[:,ids]@delta[None,:,:,:,None])[...,0]+skin.pos[:,ids]
    # Fit the three non-dominant influences. The first gets the remainder.
    A=(posed[:,:,1:]-posed[:,:,0:1]).transpose(1,0,3,2).reshape(len(ids),-1,3)
    A*=w[:,None,1:]>0.
    residual=(target-(posed*w[None,:,:,None]).sum(2)).transpose(1,0,2).reshape(len(ids),-1,1)
    At=A.transpose(0,2,1)
    step=np.linalg.solve(At@A+np.eye(3)*.1,At@residual)[:,:,0]
    trial=w+np.column_stack([-step.sum(1),step])
    trial=np.maximum(trial,0.)
    trial/=trial.sum(1,keepdims=True)
    def error(weights):
        return np.linalg.norm((posed*weights[None,:,:,None]).sum(2)-target,axis=2).max(0)
    before,after=error(w),error(trial)
    use=after<before
    w[use]=trial[use]
    order=np.argsort(-w,axis=1)
    return np.take_along_axis(ids,order,axis=1),np.take_along_axis(w,order,axis=1),np.minimum(before,after)


def refine(mesh,skin,budget,tick,limit=.08):
    v=np.asarray(mesh.vertices)
    f=np.asarray(mesh.faces)
    e=edge_faces(f).astype(np.int64)
    xyz=skin.points(v)
    # Prefer extended edges of curved regions. Do not bend rigid components
    # or thin regions already constrained by tiny facets.
    a,b,p,q=e.T
    edge=v[b]-v[a]
    n1=np.cross(edge,v[p]-v[a])
    n2=np.cross(v[q]-v[a],edge)
    cos=(n1*n2).sum(1)/np.maximum(1.e-10,np.linalg.norm(n1,axis=1)*np.linalg.norm(n2,axis=1))
    length=np.linalg.norm(edge,axis=1)
    height=np.minimum(np.linalg.norm(n1,axis=1),np.linalg.norm(n2,axis=1))/np.maximum(length,1.e-6)
    merit=length*(1.+np.sqrt(np.clip(1.-cos,0.,1.)))
    locked=np.array([name.startswith(("Wheel.","Detail.")) for name in skin.names])
    valid=(height>.65)&(height>.22*length)&(length>1.1)&~locked[skin.ids[e[:,:2],0]].any(1)
    choices=np.flatnonzero(valid)
    rank=choices[np.argsort(-merit[choices])]
    accepted=[]
    for start in range(0,len(rank),2048):
        chunk=rank[start:start+2048]
        ids,w,dist=interpolate(skin,xyz,v,e[chunk,:2])
        good=dist<limit
        accepted.append((chunk[good],ids[good],w[good],dist[good]))
        if sum(len(x[0]) for x in accepted)>=budget:break
    if not accepted:raise ValueError("No edges eligible for subdivision")
    chosen,ids,w,dist=[np.concatenate(group)[:budget] for group in zip(*accepted)]
    if not len(chosen):raise ValueError("Midpoint motion could not be preserved")
    # A new diagonal could cross a very narrow corner and stretch several
    # times as much as the old edges. Discard its split and retessellate.
    for _ in range(8):
        vertices,faces=triangles(v,f,e,chosen)
        expanded=replace(skin,ids=np.vstack((skin.ids,ids)),weights=np.vstack((skin.weights,w)))
        posed=expanded.points(vertices)
        links=edge_faces(faces)[:,:2]
        links=links[links[:,1]>=len(v)]
        a,b=links.T
        rest_len=np.linalg.norm(vertices[a]-vertices[b],axis=1)
        unsafe=rest_len<.42
        for frame in posed:
            length=np.linalg.norm(frame[a]-frame[b],axis=1)
            unsafe|=(length>1.78*rest_len)|(length<.56*rest_len)
        if not unsafe.any():break
        discard=links[unsafe].ravel()-len(v)
        keep=np.ones(len(chosen),bool)
        keep[discard[discard>=0]]=False
        chosen,ids,w,dist=chosen[keep],ids[keep],w[keep],dist[keep]
        if not len(chosen):raise ValueError("No motion-safe edge splits")
    else:
        raise ValueError("Unstable triangulation")
    updated=trimesh.Trimesh(vertices,faces,process=False)
    if (not updated.is_volume or updated.euler_number!=mesh.euler_number or
        updated.body_count!=mesh.body_count or len(faces)!=len(f)+2*len(chosen)):
        raise ValueError("Subdivision changed the connectivity")
    tick(("split",len(chosen),"max_error_px",float(dist.max()),"faces",len(faces)))
    return updated,expanded