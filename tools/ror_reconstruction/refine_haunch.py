"""Join the two animated surfaces under the cloth and fit the donor's full stride to the harness."""
import argparse
from dataclasses import replace

import numpy as np
from scipy import sparse,ndimage as ndi
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import trimesh

from night_worker import save,sha
from refine_cart_views import Kernels,light,gpu
from refine_coach_fix import untangle
from refine_correct import schedule
from refine_fit import Skin
from refine_pitch_fit import evaluate
from refine_source import output_folder
from refine_subframe import affine
from rig_gltf import read_mesh


def posterior(p,f,cut):
    _,y,z=p.T
    mask=(y>cut-np.clip((60.-z)*1.5,0,20))&(z<141)
    cells=f[mask[f].all(1)]
    graph=sparse.csr_matrix((np.ones(cells.size),(cells.ravel(),np.roll(cells,1,1).ravel())),shape=(len(p),len(p)))
    labels=connected_components(graph,directed=False)[1]
    return labels==np.argmax(np.bincount(labels))


def rim(p,f,reverse):
    edges=np.stack([f,np.roll(f,-1,1)],2).reshape(-1,2)
    _,idx,n=np.unique(np.sort(edges,axis=1),axis=0,return_counts=True,return_index=True)
    pairs=edges[idx[n==1]]
    link=dict(pairs[:,::-1] if reverse else pairs)
    if not len(link) or len(link)!=len(pairs) or n.max()>2:raise ValueError("Invalid section")
    path=[min(link)]
    while path[-1] in link:path.append(link.pop(path[-1]))
    if link or path.pop()!=path[0]:raise ValueError("Open ring or several rings")
    arc=np.asarray(path)
    x,_,z=p[arc].T
    start=np.argmin((z-133)**2+x*x)
    arc=np.roll(arc,-start)
    length=np.linalg.norm(p[arc]-p[np.roll(arc,1)],axis=1)
    u=np.r_[0.,length[1:].cumsum()]/length.sum()
    return arc,u


def join(front,rear):
    a,u=front
    b,v=rear
    i=j=0
    ua=np.r_[u,1.]
    vb=np.r_[v,1.]
    faces=[]
    coords=[]
    while i<len(a) or j<len(b):
        x,y=a[i%len(a)],b[j%len(b)]
        if j==len(b) or (i<len(a) and ua[i]+ua[i+1]<vb[j]+vb[j+1]):
            faces.append((x,a[(i+1)%len(a)],y))
            coords.append(((ua[i],0.),(ua[i+1],0.),(vb[j],1.)))
            i+=1
        else:
            faces.append((x,b[(j+1)%len(b)],y))
            coords.append(((ua[i],0.),(vb[j+1],1.),(vb[j],1.)))
            j+=1
    return np.asarray(faces),np.asarray(coords)


def blend(pts,f,border,steps=22):
    n=pts.shape[1]
    adj=sparse.csr_matrix((np.ones(f.size),(f.ravel(),np.roll(f,1,1).ravel())),shape=(n,n))
    adj=sparse.diags(1./np.asarray(adj.sum(1)).ravel())@adj
    dist=np.full(n,100.)
    dist[border]=0.
    for i in range(1,8):
        mask=(dist>i)&((adj@(dist<i).astype(float))>0.)
        dist[mask]=i
    which=np.flatnonzero(dist<8.)
    w=(.65*np.clip(1.-dist[which]/8,0.,1.))[:,None]
    mat=adj[which]
    p=pts.transpose(1,0,2).reshape(n,-1).copy()
    for _ in range(steps):p[which]+=w*(mat@p-p[which])
    return p.reshape(n,-1,3).transpose(1,0,2),which


def fit_rear(p):
    x,y,z=p.transpose(2,0,1)
    # The upper legs move inside both wooden shafts.
    q=np.clip((np.abs(z+.38*y-70.)-11.)/15.,0.,1.)
    limit=33.+12.*q*q*(3.-2.*q)
    side=np.maximum(abs(x)-limit+5.,0.)
    x=x+np.sign(x)*(5.*np.tanh(side/5.)-side)
    # Leave space for the front wall and its trim. Leave the extended hooves free.
    back=ndi.gaussian_filter1d(np.interp(np.arange(-50,230),[24,39,50,62,81,96,109,122],[58,22,4,-10,-22,-24,-23,-24]),6.)
    back=np.interp(z,np.arange(-50,230),back)
    d=np.maximum(y-back+7.,0.)
    y=y-.79*(d-7.*np.tanh(d/7.))
    return np.stack([x,y,z],axis=-1)


def assemble(poses,f,tag,rear,faces,front_cut=-74.,rear_cut=-65.):
    mask=tag=="Horse"
    keep=np.ones(len(tag),bool)
    keep[mask]=~posterior(poses[0,mask],np.searchsorted(np.flatnonzero(mask),f[mask[f[:,0]]]),front_cut)
    new=posterior(rear[0],faces,rear_cut)
    front_ids=np.flatnonzero(keep[f].all(1))
    rear_ids=np.flatnonzero(new[faces].all(1))
    a=np.unique(f[front_ids])
    b=np.unique(faces[rear_ids])
    fa=np.searchsorted(a,f[front_ids])
    fb=np.searchsorted(b,faces[rear_ids])+len(a)
    raw=np.concatenate([poses[:,a],fit_rear(rear[:,b])],axis=1)
    l=rim(raw[0],fa,True)
    r=rim(raw[0],fb,False)
    bridge,uv=join(l,r)
    tri=np.vstack([fa,fb,bridge])
    points,moved=blend(raw,tri,np.r_[l[0],r[0]])
    return points,tri,a,b,front_ids,rear_ids,bridge,uv,moved


def resample(src):
    from refine_silhouette_fit import read
    sk=Skin.load(output_folder(read(src/"result.json")["rig"],src.name)/"skin.npz")
    with np.load(src/"correction.npz") as pack:
        v=pack["base"]
        q=pack["shape"]
        w=pack["weights"]
        reference=pack["points"]
    if len(w)!=30:raise ValueError("Check donor cycle")
    # Evaluate the donor rig at the 45 desired instants, including the wrap.
    idx,res=np.divmod(np.arange(45)*2,3)
    alpha=res[:,None]/3.
    weights=(1.-alpha)*w[idx]+alpha*w[(idx+1)%30]
    field=affine(sk,3)[::2]
    donor=evaluate(field,gpu(v),gpu(weights),gpu(q)).cpu().numpy()
    if abs(donor[::3]-reference[::2]).max()>.001:raise ValueError("Registration")
    return donor.astype(float)-[0.,86.,0.]


def donor_data(src):
    with np.load(src/"correction.npz") as p:
        rest=p["base"]
        scale=float(p["scale"])
    v,_,tri,uv,image=read_mesh(src/"walk.glb")
    d,i=cKDTree(rest).query(v/scale)
    if d.max()>.001 or len(np.unique(i))!=len(rest):raise ValueError("Check donor weld")
    return i[tri],uv[tri],image


def attach(sk,tag,pack,points,a):
    # Choose neighbours in motion space so that the passing legs cannot trade weights.
    ref=np.flatnonzero(tag=="Horse")
    def tracks(p):return p[::6].transpose(1,0,2).reshape(p.shape[1],-1)
    dist,ix=cKDTree(tracks(pack["points"][:,ref])).query(tracks(points[:,len(a):]),12)
    ix=ref[ix]
    weight=1./(36.+dist**2)
    indices=sk.ids[ix]
    contribution=sk.weights[ix]*weight[...,None]
    table=np.zeros((len(dist),len(sk.names)))
    np.add.at(table,(np.arange(len(dist))[:,None,None],indices),contribution)
    ids=np.argsort(-table,axis=1)[:,:4]
    values=np.take_along_axis(table,ids,axis=1)
    return replace(sk,ids=np.vstack([sk.ids[a],ids]),weights=np.vstack([sk.weights[a],values/values.sum(1,keepdims=True)]))


def refit(sk,mesh,desired):
    M=affine(sk,1).cpu().numpy().astype(float)
    if np.min(np.linalg.det(M[...,:3]))<.01:raise ValueError("Singular skin blend")
    q=np.linalg.solve(M[...,:3],(desired-M[...,3])[...,None])[...,0]-mesh.vertices
    weights=schedule(len(q),len(q))
    shape=np.linalg.solve(weights,q.reshape(len(q),-1)).reshape(q.shape)
    return weights,shape


def build(src,donor,dest):
    old=Skin.load(src/"skin.npz")
    tag=np.load(src/"standing.npz")["roles"]
    with np.load(src/"correction.npz") as pack:pack=dict(pack)
    poses=np.concatenate([pack["points"],pack["base"][None]])
    f=np.load(src/"surface.npz")["f"]
    rear=resample(donor)
    faces,_,_=donor_data(donor)
    pts,tri,a,b,ai,bi,patch,uv,moved=assemble(poses,f,tag,np.concatenate([rear,rear[:1]]),faces)
    roles=np.r_[tag[a],np.full(len(b),"Horse")]
    mesh=trimesh.Trimesh(pts[-1],tri,process=False)
    if not mesh.is_volume or not (roles[moved]=="Horse").all():raise ValueError("Check bridge")
    sk=attach(old,tag,pack,pts[:-1],a)
    w,q=refit(sk,mesh,pts[:-1])
    live=np.arange(len(roles))>=len(a)
    live[moved]=True
    # Seam includes the lower edge of the blanket near the moving foreleg.
    live|=(roles=="Horse")&(mesh.vertices[:,1]>-110.)
    fixed=np.flatnonzero(~live[:len(a)])
    q[:,fixed]=np.linalg.solve(w,pack["weights"]@pack["shape"][:,a[fixed]].reshape(len(pack["weights"].T),-1)).reshape(len(w),-1,3)
    print("contact fitting",len(a),len(b),len(patch),mesh.area_faces.min(),flush=True)
    mesh,q,log,times,proof=untangle(Kernels(),mesh,sk,q,live)
    points=evaluate(affine(sk,1),gpu(mesh.vertices),gpu(w),gpu(q)).cpu().numpy()
    change=np.linalg.norm(points-pts[:-1],axis=2)
    print("corrections",change.max(),change[:,~live].max(),flush=True)
    if change[:,~live].max()>.001 or not mesh.is_volume:raise ValueError("Changed protected parts")
    dest.mkdir(exist_ok=False,parents=True)
    sk.save(dest/"skin.npz")
    np.savez(dest/"standing.npz",roles=roles)
    np.savez(dest/"surface.npz",v=mesh.vertices,f=tri)
    np.savez(dest/"bridge.npz",a=a,b=b,ai=ai,bi=bi,uv=uv,moved=moved)
    np.savez(dest/"correction.npz",scale=pack["scale"],base=mesh.vertices,points=points,weights=w,shape=q)
    save(dest/"result.json",dict(parent=src.parent.name,source=sha(src/"result.json"),donor=donor.parent.name,
         reference=sha(donor/"result.json"),rear=len(b),front=int((roles[:len(a)]=="Horse").sum()),
         bridge=len(patch),samples=len(points)*128,history=log,additional=times,proof=proof,
         peak=float(change.max()),files={p.name:sha(p) for p in dest.iterdir()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("src","donor","dest"):parser.add_argument(arg)
    args=parser.parse_args()
    light()
    build(output_folder(args.src,"chariot_archer"),output_folder(args.donor,"heavy_cavalry"),
          output_folder(args.dest,"chariot_archer"))