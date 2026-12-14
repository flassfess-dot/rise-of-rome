"""Biped reconstruction in the native game pixel coordinate system (Z is up)."""
import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.csgraph import dijkstra
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares


def normalized(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-8)


def observe(points,side):
    x,y,z=points.T
    leg=points[(x*side>3.5)&(x*side<17.5)&(z<49)]
    foot=leg[leg[:,2]<25]
    if len(foot)<35:
        raise ValueError("Insufficient observations for a separate foot")
    # A small detached foreground region can sit well ahead of the visible
    # shoe in side views. Pick the dominant continuous interval before fitting.
    order=np.argsort(foot[:,1])
    intervals=np.split(order,np.flatnonzero(np.diff(foot[order,1])>3.5)+1)
    foot=foot[max(intervals,key=len)]
    low=np.percentile(foot[:,2],1)
    toes=foot[foot[:,2]<low+11]
    toe=np.percentile(toes[:,1],3)
    sole=[]
    for h in np.arange(2,22,2):
        section=foot[np.abs(foot[:,1]-toe-h)<1.6]
        if len(section)>5:
            sole.append([h,np.percentile(section[:,2],7)])
    if len(sole)<3:
        raise ValueError("No visible sole")
    # Prefer the lower envelope, avoiding the upper edge of the shoe.
    sole=np.asarray(sole)
    slope=np.polyfit(sole[:,0],sole[:,1],1)[0]
    ratio=np.arctan(np.clip(slope,-.42,2.4))
    ankle_y=toe+17*np.cos(ratio)-6*np.sin(ratio)
    ankle_z=low+7+12*np.sin(ratio)
    bands=[]
    for height in range(14,44,4):
        slab=leg[np.abs(leg[:,2]-height)<2.6]
        if len(slab)>7:
            # Favour the main section in the leg band in the presence of equipment.
            med=np.median(slab[:,1])
            slab=slab[np.abs(slab[:,1]-med)<13]
            if len(slab)>5:
                bands.append([*np.median(slab[:,:2],axis=0),height])
    bands=np.asarray(bands)
    if len(bands)<3:
        raise ValueError("Insufficient shin observations")
    xs,ys,zs=bands.T
    def objective(t):
        ax,ay,az,kx,ky,kz=t
        frac=np.clip((zs-az)/max(kz-az,1),0,1.15)
        weight=np.clip((zs-az+3)/6,.08,1)
        return np.r_[weight*(ax+(kx-ax)*frac-xs)*.75,
                     weight*(ay+(ky-ay)*frac-ys),
                     .35*(ax-np.median(xs[:3])),.9*(az-ankle_z),
                     .6*(ay-ankle_y),.5*(kx-9*side),.6*(kz-40-.34*(az-9)),
                     .7*(np.linalg.norm(t[:3]-t[3:])-32)]
    initial=[xs[0],ankle_y,ankle_z,side*9,ys[-1],41]
    solution=least_squares(objective,initial,loss="soft_l1",f_scale=2,max_nfev=18)
    return np.r_[solution.x,ratio]


def leg_tracks(clouds):
    tracks=np.full((len(clouds),2,7),np.nan)
    for idx,side in enumerate((1,-1)):
        for phase,points in enumerate(clouds):
            try:
                tracks[phase,idx]=observe(points,side)
            except ValueError as exc:
                print("Occluded leg sample",side,phase,exc,flush=True)
        valid=np.flatnonzero(np.isfinite(tracks[:,idx]).all(1))
        if (len(valid)<.8*len(clouds) or
                np.max(np.diff(np.r_[valid,valid[0]+len(clouds)]))>5):
            raise ValueError(f"Unreliable foot track at side {side}")
        for k in range(tracks.shape[-1]):
            tracks[:,idx,k]=np.interp(np.arange(len(clouds)),valid,tracks[valid,idx,k],period=len(clouds))
    tracks=gaussian_filter1d(tracks,.74,axis=0,mode="wrap")
    ankle,knee,pitch=tracks[:,:,:3],tracks[:,:,3:6],tracks[:,:,6]
    # Least squares directions are noisy. Restore a constant leg length across the loop.
    direction=normalized(knee-ankle)
    tibia=np.median(np.linalg.norm(knee-ankle,axis=2))
    knee=ankle+tibia*direction
    hip=knee.copy()
    hip[:,:,0]=np.array([9.,-9.])
    hip[:,:,1]=.22*knee[:,:,1]
    hip[:,:,2]=75
    hip=knee+34*normalized(hip-knee)
    foot=ankle-18*np.stack([np.zeros_like(pitch),np.cos(pitch),np.sin(pitch)],axis=2)
    chain=np.stack([hip,knee,ankle,foot],axis=2)
    return chain


def bind_legs(v,f,chain):
    """Use geodesic reachability from the two feet to avoid transferring skin weights."""
    segments=np.diff(chain,axis=1)
    rel=v[:,None,None]-chain[None,:,:3]
    alpha=np.clip((rel*segments).sum(-1)/(segments**2).sum(-1),0,1)
    distances=np.linalg.norm(rel-segments*alpha[...,None],axis=-1)
    a,b,c=f.T
    a,b=np.r_[a,b,c],np.r_[b,c,a]
    length=np.linalg.norm(v[a]-v[b],axis=1)
    graph=sparse.csr_matrix((length,(a,b)),shape=(len(v),len(v)))
    seeds=np.argmin(distances[:,:,2]+.3*v[:,2,None],axis=0)
    geodesic=dijkstra(graph,directed=False,indices=seeds).T
    # Distinct bone labels and a continuous blend zone at hip, ankle and knee.
    side=(geodesic+.6*distances.min(2)).argmin(axis=1)
    i=np.arange(len(v))
    seg=distances[i,side].argmin(axis=1)
    d=distances[i,side,seg]
    t=alpha[i,side,seg]
    widths=np.linalg.norm(segments,axis=-1)
    along=widths[side,seg]*t + np.cumsum(np.c_[np.zeros(2),widths],axis=1)[side,seg]

    def smooth(x):
        x=np.clip(x,0,1)
        return x*x*(3-2*x)
    knee=smooth((along-widths[side,0]+7)/14)
    ankle=smooth((along-widths[side,:2].sum(1)+6)/12)
    strength=smooth((63-v[:,2])/22)*smooth((17-d)/7)*np.isfinite(geodesic.min(1))
    ids=np.arange(3)[None,:]+3*side[:,None]
    return ids,np.column_stack([1-knee,knee-ankle,ankle]),strength


def leg_transforms(tracks,bind):
    def orientation(p):
        direction=normalized(np.diff(p,axis=2))
        left=normalized(np.cross(direction,[1.,0,0]))
        return np.stack((np.cross(left,direction),left,direction),axis=-1)
    axes=orientation(tracks).reshape(len(tracks),6,3,3)
    world=axes@axes[bind].transpose(0,2,1)
    positions=tracks[:,:,:3].reshape(len(tracks),6,3)
    tips=tracks[bind,:,1:].reshape(6,3)
    return positions[bind],tips,world,positions


def skin_points(v,indices,weights,joints,rotations,positions):
    rel=v[:,None]-joints[indices]
    return np.stack([(weights[:,:,None]*(np.einsum("vkij,vkj->vki",r[indices],rel)+p[indices])).sum(1)
                     for r,p in zip(rotations,positions)])