"""Preserve original walk away from the seam; solve shoulder, elbow and grip motion."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, label
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from refine_shield_geometry import (C0,R0,S0,E0,CUT,ARM,FIST,HOLE,PLATE,OUT,SOURCE,read_mesh,
                                    RADIUS,RISE,THICK,arm_rings,unit)


def smooth(x):
    a=np.clip(x,0,1)
    return a*a*(3-2*a)


def elbows(data):
    # Triangulate only exposed skin, bounded by the arm prior, ignoring other limbs.
    ref=data["ref"]
    cams=data["basis"]
    scale=float(data["scale"])
    anchor=data["anchor"]
    obs=[]
    for t in range(ref.shape[1]):
        A=[np.eye(3)*.74]
        B=[E0*.74]
        for d in range(14,21):
            p=cams[d,:2]
            expected=p@E0/scale+anchor
            r,g,b,a=ref[d,t].astype(np.int16).transpose(2,0,1)
            lab,n=label((r>116)&(r>1.16*g)&(g>1.05*b)&(a>127)&(g>62)&(b>45))
            for j in range(1,n+1):
                y,x=np.where(lab==j)
                if len(x)<8:continue
                pt=np.array([x.mean(),y.mean()])
                if np.linalg.norm(pt-expected)<6.8:
                    w=min(1.,np.sqrt(len(x)/55))
                    A.append(w*p)
                    B.append(w*scale*(pt-anchor))
        obs.append(np.linalg.lstsq(np.vstack(A),np.hstack(B),rcond=None)[0])
    return gaussian_filter1d(obs,1.05,axis=0,mode="wrap")


def links(a,b):
    return np.array([Rotation.align_vectors(unit(v)[None],unit(a)[None])[0].as_matrix() for v in b])


def round_edges(xyz):
    """Retract remnants of the old lower lip and upper tip with a monotone Y warp."""
    x,y,z=xyz.T
    low=smooth((z-.516)/.11)*smooth((.82-z)/.122)*smooth((x+.092)/.147)
    high=smooth((z-1.42)/.089)*smooth((1.644-z)/.094)
    w=low*.19+high*.32
    xyz[:,1]+=w*np.logaddexp(0.,(-y-.161)/.041)*.041
    return xyz


def solve(span=.128):
    v0,n0,f0,*_=read_mesh(SOURCE)
    part=np.load(OUT/"parts.npz")
    v,f,t=part["v"],part["f"],part["types"]
    data=np.load(OUT/"observed.npz")
    orig=data["q"]
    path=arm_rings()[0]
    dist,j=cKDTree(v0).query(v)
    # Copy all unmodified samples exactly; fade to a smooth continuation near the cut.
    hand=np.unique(f[(t>=FIST)&(t<PLATE)])
    limb=np.unique(f[(t>=ARM)&(t<PLATE)])
    cap=np.unique(f[(t>=CUT)&(t<ARM)])
    old=np.unique(f[t<CUT])
    same=old[dist[old]<1.e-7]
    near=cKDTree(v[np.union1d(cap,limb)]).query(v)[0]
    selected=same[near[same]<.35]
    near[dist>1.e-7]=0
    patch=np.where((near<span)&(np.arange(len(v))<int(part["split"])))[0]
    q=v[None]+orig[:,j]-v0[j]
    # A rigid bridge keeps tiny cut triangles valid even far from original samples.
    fixed=selected[(v[selected,2]>1.03)&(v[selected,2]<1.43)&(v[selected,0]>-.19)]
    a=v[fixed]
    b=orig[:,j[fixed]]
    orient=np.array([Rotation.align_vectors(p-p.mean(0),a-a.mean(0))[0].as_matrix() for p in b])
    def chest(x):
        return (x-a.mean(0))@orient.transpose(0,2,1)+b.mean(1)[:,None]
    dx=chest(v[patch])-v[patch]
    width=.077+(span-.077)*smooth((v[patch,2]-.661)/.136)*smooth((1.53-v[patch,2])/.144)
    w=smooth(near[patch]/width)[None,:,None]
    q[:,patch]=w*q[:,patch]+(1-w)*(v[patch]+dx)
    # Keep the seam fold locally rigid to prevent it inverting between frames.
    for centre in ([-.137,-.205,.65],[.241,-.172,.644]):
        distance=np.linalg.norm((v-centre)/[.044,.053,.044],axis=1)
        ids=np.where(distance<1.6)[0]
        weld=(1-smooth((distance[ids]-.54)/1.06))[:,None]
        for k,key in enumerate(q):
            src=v[ids]
            dst=key[ids]
            mid=src.mean(0)
            rot=Rotation.align_vectors(dst-dst.mean(0),src-mid)[0].as_matrix()
            aligned=(src-mid)@rot.T+dst.mean(0)
            key[ids]+=weld*(aligned-dst)*.36
    a0=chest(S0[None])[:,0]
    m=np.load(OUT/"motion.npz")
    c=m["centres"].copy()
    rot=m["rotations"]
    elbow=elbows(data)
    # Measure remaining clearance in the local bowl coordinates, including the hem.
    ids=np.setdiff1d(np.arange(int(part["split"])),limb)
    rest=v.copy()
    rest[ids]=round_edges(rest[ids])
    for key in q:key[ids]=round_edges(key[ids])
    loc=(q[:,ids]-c[:,None])@rot
    radii=np.linalg.norm(loc[:,:,:2],axis=2)
    gap=RISE*(1-(np.minimum(radii,RADIUS)/RADIUS)**2)-THICK-loc[:,:,2]
    worst=np.min(np.where(radii<RADIUS+.011,gap,9),axis=1)
    reserve=np.maximum(.013-worst,.002)
    print("Bowl clearance before fit",np.round(worst,3),flush=True)
    offset=gaussian_filter1d(reserve,1.12,mode="wrap")
    offset+=np.maximum(0, reserve-offset-.002)
    c+=rot[:,:,2]*offset[:,None]
    # Keep elbow rotation small and follow shield transport when the forearm is extended.
    elbow=E0+.58*(elbow-elbow.mean(0))+.36*(c-C0)+.16*(a0-S0)
    r1=links(E0-S0,elbow-a0)
    r2=links(C0-E0,c-elbow)
    r3=rot@R0.T
    rots=np.stack([r1,r2,r3,r3],axis=1)
    pivots=np.array([S0,E0,C0,C0])
    centres=np.stack([a0,elbow,c,c],axis=1)
    trans=centres-(rots@pivots[...,None])[...,0]
    def pose(b,idx):
        return v[idx]@rots[:,b].transpose(0,2,1)+trans[:,b,None]
    distance=np.linalg.norm(v[limb,None]-path,axis=2)
    s=np.average(np.broadcast_to(np.linspace(0,1,len(path)),distance.shape),axis=1,
                 weights=np.exp(-(distance/.044)**2))
    first,second,third=[smooth((s-l)/width)[None,:,None] for l,width in ((.14,.28),(.45,.24),(.64,.19))]
    attach=smooth(cKDTree(v[cap]).query(v[limb])[0]/.087)[None,:,None]
    first*=attach
    second*=attach
    third*=attach
    for b,factor in enumerate([first,second,third]):
        q[:,limb]=q[:,limb]*(1-factor)+pose(b,limb)*factor
    q[:,hand]=pose(2,hand)
    shield=np.arange(int(part["split"]),len(v))
    q[:,shield]=pose(3,shield)
    bone=np.full(len(v),-1,dtype=int)
    bone[limb]=(s>.55).astype(int)+(s>.79)
    bone[hand]=2
    bone[shield]=3
    print("Elbow positions",elbow.min(0),elbow.max(0),"Unchanged",np.count_nonzero(near>span))
    np.savez(OUT/"posed.pending.npz",q=q,rots=rots,trans=trans,pivots=pivots,bone=bone,
             nearest=j,centres=centres,offset=offset,near=near,rest=rest)
    (OUT/"posed.pending.npz").replace(OUT/"posed.npz")


if __name__=="__main__":
    solve()
