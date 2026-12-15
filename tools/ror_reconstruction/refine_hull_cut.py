"""Section a skinned surface, interpolate cut weights and seal plain YZ boundaries."""
from dataclasses import replace
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
import trimesh

from refine_fair import blend_weights


def section(mesh,skin,radius=66.,slope=.76,*,margin=None,keep_all=False):
    v=np.asarray(mesh.vertices)
    f=np.asarray(mesh.faces)
    if margin is None:margin=radius+slope*v[:,2]-np.abs(v[:,0])
    if margin.shape!=(len(v),) or not np.isfinite(margin).all():raise ValueError("Invalid cutting field")
    inside=margin>0
    side=inside[f].sum(1)
    edges=mesh.edges_unique
    edges=edges[inside[edges[:,0]]!=inside[edges[:,1]]]
    if not len(edges):raise ValueError("Section does not cut any edges")
    a,b=edges.T
    t=margin[a]/(margin[a]-margin[b])
    v=np.vstack([v,v[a]+t[:,None]*(v[b]-v[a])])
    cut={tuple(pair):i+len(inside) for i,pair in enumerate(edges)}
    polys=[]
    for face in f[(side==1)|(side==2)]:
        path=[]
        for i,j in zip(face,np.roll(face,-1)):
            if inside[i]:path.append(i)
            if inside[i]!=inside[j]:path.append(cut[min(i,j),max(i,j)])
        polys.append(path[:3])
        if len(path)==4:polys.append([path[0],path[2],path[3]])
    f=np.vstack((f[side==3],np.asarray(polys,dtype=np.int64).reshape(-1,3)))
    if not keep_all:
        edges=np.vstack((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]))
        graph=sparse.csr_matrix((np.ones(len(edges)),edges.T),shape=(len(v),)*2)
        _,labels=connected_components(graph,directed=False)
        main=np.argmax(np.bincount(labels))
        f=f[labels[f[:,0]]==main]
    original,inv=np.unique(f.reshape(-1),return_inverse=True)
    f=inv.reshape(-1,3)
    v=v[original]
    w=np.zeros((len(inside),max(4,len(skin.names))))
    np.add.at(w,(np.arange(len(w))[:,None],skin.ids),skin.weights)
    ids,weights=blend_weights(w[a]*(1-t[:,None])+w[b]*t[:,None])
    ids[weights==0.]=0
    rig=replace(skin,weights=np.vstack([skin.weights,weights])[original],ids=np.vstack([skin.ids,ids])[original])
    edges=np.vstack((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]))
    _,i,n=np.unique(np.sort(edges,1),return_index=True,return_counts=True,axis=0)
    wall=edges[i[n==1]]
    link=dict(wall[:,::-1])
    if n.max()>2 or len(link)!=len(wall):raise ValueError("Nonmanifold cut")
    loops=[]
    while link:
        loop=[next(iter(link))]
        while loop[-1] in link:loop.append(link.pop(loop[-1]))
        if loop[0]!=loop[-1]:raise ValueError("Open cut loop")
        loops.append(np.array(loop[:-1]))
    return v,f,rig,loops


def cap(v,loop):
    """Triangulate a simple, outward boundary on the local YZ plane."""
    ids=loop.copy()
    p=v[ids,1:]*np.array([np.sign(v[ids[0],0]),1.])
    def cross(a,b):
        return a[...,0]*b[...,1]-a[...,1]*b[...,0]
    if cross(p,np.roll(p,-1,0)).sum()<=0:raise ValueError("Invalid nested or inward boundary")
    faces=[]
    while len(ids)>3:
        a=np.roll(p,1,0)
        c=np.roll(p,-1,0)
        area=cross(p-a,c-a)
        quality=area/(((c-a)**2+(p-a)**2+(c-p)**2).sum(1)+1.e-10)
        for i in np.argsort(-quality):
            if area[i]<1.e-9:raise ValueError("Degenerate cut")
            blocked=((cross(p[i]-a[i],p-a[i])>=-1.e-10)&(cross(c[i]-p[i],p-p[i])>=-1.e-10)&
                     (cross(a[i]-c[i],p-c[i])>=-1.e-10))
            adj=np.array([i-1,i,(i+1)%len(ids)])
            blocked[adj]=False
            if blocked.any():continue
            faces.append(ids[adj])
            ids=np.delete(ids,i)
            p=np.delete(p,i,axis=0)
            break
    faces.append(ids)
    return np.array(faces)


def trim(mesh,skin,radius=66.5,slope=.75):
    v,f,rig,loops=section(mesh,skin,radius,slope)
    joined=np.vstack([f]+[cap(v,x) for x in loops])
    out=trimesh.Trimesh(v,joined,process=False)
    if not out.is_volume or out.body_count!=1 or out.area_faces.min()<1.e-7:
        raise ValueError("Invalid trim or cap")
    return out,rig,len(f)