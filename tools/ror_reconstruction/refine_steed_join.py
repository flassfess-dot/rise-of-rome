"""Join the two disconnected plume tips. Restore the second one from the archer's horse."""
import argparse
from shutil import copyfile

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from night_worker import save,sha
from refine_action_bundle import checked
from refine_cart_views import Kernels,light
from refine_passenger_fit import prove
from refine_rim_fit import read
from refine_source import output_folder


def comp(roles,faces):
    ids=np.flatnonzero(roles=="Horse")
    tri=np.searchsorted(ids,faces[(roles[faces]=="Horse").all(1)])
    gr=sparse.coo_matrix((np.ones(tri.size),(tri.ravel(),np.roll(tri,1,1).ravel())),shape=(len(ids),len(ids)))
    _,lab=connected_components(gr,directed=False)
    return ids[lab==np.argmax(np.bincount(lab))],ids[lab!=np.argmax(np.bincount(lab))]


def length(q):return np.linalg.norm(q,axis=-1)


def dot(a,b):return (a*b).sum(-1)


def unit(q):return q/np.maximum(length(q)[...,None],1.e-12)


def normal(p):return unit(np.cross(p[...,1,:]-p[...,0,:],p[...,2,:]-p[...,0,:]))


def pairs(p,f,tag):
    main,tip=comp(tag,f)
    x=np.vstack((p["base"][None],p["points"]))
    qid=np.flatnonzero(np.isin(f[:,0],tip))
    adj=main[cKDTree(p["base"][tip]).query(p["base"][main])[0]<10.]
    pid=np.flatnonzero(np.isin(f,adj).any(1))
    a=x[:,f[pid]]
    b=x[:,f[qid]]
    gap=b.mean(-2)[:,None]-a.mean(-2)[:,:,None]
    r=length(gap)
    direction=unit(gap)
    alpha=dot(normal(a)[:,:,None],direction)
    beta=-dot(normal(b)[:,None],direction)
    score=np.minimum(alpha,beta)
    return x,pid,qid,r,score,alpha,beta


def strip(a,b,twist,pattern):
    right=np.roll(b[:,::-1],twist,axis=1)
    result=[]
    for i in range(3):
        j=(i+1)%3
        u,v,w,z=a[:,i],a[:,j],right[:,j],right[:,i]
        result.extend(((u,v,z),(v,w,z)) if pattern&(1<<i) else ((u,v,w),(u,w,z)))
    return np.array(result).transpose(2,0,1)


def ranks(x,patch):
    y=x[:,patch]
    e0=y[...,1,:]-y[...,0,:]
    e1=y[...,2,:]-y[...,0,:]
    norm=np.cross(e0,e1)
    chord=length(norm)
    longest=np.maximum(np.maximum(length(e0),length(e1)),length(e0-e1))
    quality=chord/np.maximum(longest**2,1.e-10)
    adjacent=dot(unit(norm),np.roll(unit(norm),1,axis=2))
    return (quality.min((0,2))+.18*quality.mean((0,2))+.055*adjacent.min((0,2))
            -.036*longest.mean((0,2))-.013*longest.max((0,2))),adjacent.min((0,2)),quality.min((0,2))


def options(p,f,tag):
    x,pid,qid,r,score,_,_=pairs(p,f,tag)
    i,j=np.where((score.min(0)>.12)&(r[1:].max(0)<3.8)&(r[0]<6.))
    if not len(i):raise ValueError("No matching sides")
    facing=score.min(0)[i,j]
    a,b=pid[i],qid[j]
    result=[]
    for twist in range(3):
        for pattern in range(8):
            patches=strip(f[a],f[b],twist,pattern)
            values,faces,quality=ranks(x,patches)
            for h in np.flatnonzero((faces>-.935)&(quality>.027)):
                score=float(values[h]+.055*min(facing[h],.5))
                result.append((score,[int(a[h]),int(b[h])],patches[h]))
    return sorted(result,key=lambda r:-r[0])


def transplant(pack,f,tag,sk,other,root=6322,dy=.55):
    donor,faces,roles,_=other
    src=comp(roles,faces)[1]
    tip=comp(tag,f)[1]
    if len(tip)!=len(src) or len(tip)!=23:raise ValueError("Check correspondence")
    patch=np.flatnonzero(np.isin(f[:,0],tip))
    from_donor=np.flatnonzero(np.isin(faces[:,0],src))
    f[patch]=tip[np.searchsorted(src,faces[from_donor])]
    return rebind(pack,sk,tip,root,donor["points"][:,src]+[0.,dy,0.],True)


def rebind(pack,sk,tip,root,target,rebase=False):
    # The old detached tip followed its own spinning bone for part of the stride.
    # Use a single blend of the same four bones as the end of the feather.
    sk.ids[tip]=sk.ids[root]
    sk.weights[tip]=sk.weights[root]
    rot=np.einsum("tkij,k->tij",sk.world[:,sk.ids[root]],sk.weights[root])
    relative=target-pack["points"][:,root,None]
    local=relative@np.linalg.inv(rot).transpose(0,2,1)
    w=pack["weights"].astype(float)
    knots=np.linalg.lstsq(w,local.reshape(len(w),-1),rcond=None)[0].reshape(len(w.T),len(tip),3)
    rest=pack["base"][root]+local[0] if rebase else pack["base"][tip]
    pack["base"][tip]=rest
    pack["shape"][:,tip]=knots+pack["base"][root]-rest+pack["shape"][:,root,None]
    points=(w@knots.reshape(len(w.T),-1)).reshape(local.shape)@rot.transpose(0,2,1)
    pack["points"][:,tip]=points+pack["points"][:,root,None]
    return np.max(length(pack["points"][:,tip]-target))


def clearance(x,f,patch):
    from refine_silhouette_basis import separating_margin
    # The unmodified rig has already been checked. Restrict narrow phase
    # to the new strip and the transferred tip, including the bind pose.
    near=np.unique(patch)
    lo=x[:,near].min(1)[:,None]
    hi=x[:,near].max(1)[:,None]
    around=np.flatnonzero((((x>=lo-15.)&(x<=hi+15.)).all(2)).any(0))
    rest=f[np.isin(f,around).any(1)]
    other=np.vstack((rest,patch))
    a=x[:,patch].astype(float)
    b=x[:,other].astype(float)
    hit=((a.min(2)[:,:,None]<=b.max(2)[:,None]+.025)&
         (a.max(2)[:,:,None]>=b.min(2)[:,None]-.025)).all(-1)
    pairs=(patch[:,None,:,None]==other[None,:,None,:]).sum((-1,-2))
    t,i,j=np.where(hit&(pairs[None]<2))
    if not len(t):return 1.
    left=a[t,i]
    right=b[t,j]
    shared=pairs[i,j]==1
    for v in (left,right):
        v[shared]+=.0002*(v[shared].mean(1,keepdims=True)-v[shared])
    d=separating_margin(left,right)
    if np.min(d)<=1.e-9:return 0.
    return float(d[~shared].min(initial=1.))


def speed(points,tip):
    centre=points[:,tip].mean(1)
    step=np.roll(centre,-1,0)-centre
    return dict(speed=float(length(step).max()),acceleration=float(length(step-np.roll(step,1,0)).max()))


def join(k,src,dest,donor=None):
    checked(src,"result.json")
    pack,f,tag,sk=read(src)
    _,tip=comp(tag,f)
    if len(tip)!=23:raise ValueError("Check isolated tip")
    before=speed(pack["points"],tip)
    root=None
    error=0.
    if donor:
        checked(donor,"result.json")
        root=6322
        if tag[root]!="Horse":raise ValueError("Check plume attachment")
        error=transplant(pack,f,tag,sk,read(donor),root)
        if error>.35:raise ValueError("Tip no longer follows original")
    else:
        root=15700
        error=rebind(pack,sk,tip,root,pack["points"][:,tip].copy())
        if error>.0002:raise ValueError("Check registration of archer plume")
    x=np.vstack((pack["base"][None],pack["points"]))
    local=np.isin(f[:,0],tip)
    if donor and clearance(x,f[~local],f[local])<.01:raise ValueError("Tip clearance")
    for score,idx,patch in options(pack,f,tag):
        rest=np.delete(f,idx,axis=0)
        gap=clearance(x,rest,patch)
        if gap>=.05:break
    else:raise ValueError("No unobstructed join")
    mesh=np.vstack((rest,patch)).astype(f.dtype)
    if len(comp(tag,mesh)[1]):raise ValueError("Unattached surface")
    after=speed(pack["points"],tip)
    print(src.name,idx,gap,before,after,flush=True)
    if donor and after["acceleration"]>=before["acceleration"]:raise ValueError("Unstable motion")
    proof,bad=prove(k,pack,mesh,sk,.015)
    if bad is not None:raise ValueError(f"Check join {bad}")
    dest.mkdir(exist_ok=False,parents=True)
    copyfile(src/"standing.npz",dest/"standing.npz")
    sk.save(dest/"skin.npz")
    np.savez(dest/"surface.npz",v=pack["base"],f=mesh)
    np.savez(dest/"correction.npz",**pack)
    save(dest/"result.json",dict(parent=src.parent.name,source=sha(src/"result.json"),proof=proof,
         donor=sha(donor/"result.json") if donor else None,root=root,tip=tip.tolist(),removed=idx,
         bridge=patch.tolist(),score=score,clearance=gap,before=before,after=after,tip_error=float(error),
         horse=True,files={p.name:sha(p) for p in dest.iterdir()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("archer")
    parser.add_argument("ordinary")
    parser.add_argument("dest")
    args=parser.parse_args()
    light()
    k=Kernels()
    archer=output_folder(args.archer,"chariot_archer")
    ordinary=output_folder(args.ordinary,"chariot")
    join(k,archer,output_folder(args.dest,archer.name))
    join(k,ordinary,output_folder(args.dest,ordinary.name),archer)