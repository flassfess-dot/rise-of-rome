"""Observe four separate leg paths at several heights, preserve identity through overlaps."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from refine_legs import normalized


# The feed identifies a common gallop at two sample rates. Sample locations
# are measured relative to the body, which is ahead of the cart origin.
OFFSETS={"chariot":-86., "chariot_archer":-86., "scythed_chariot":-86.,
         "cavalry":0., "heavy_cavalry":0., "horse_archer":0., "scout":0.}


def observe(pts,origin,side,front):
    # Work in the same local coordinates for all members of this family.
    x,y,z=pts.T
    y=y-origin
    valid=(x*side>7)&(x*side<21)&(z<63)&(z>-4)
    if origin:
        valid &= (y<114)|(z<25)  # exclude the floor of the cart
    valid &= (y< -6) if front else (y>= -6)
    points=pts[valid].copy()
    points[:,1]-=origin
    x,y,z=points.T
    if len(points)<40:
        raise ValueError("No hoof observations")
    sign=-1 if front else 1
    # The tips and joints stay separate when crossed in projection.
    low=np.percentile(z,1)
    toe=points[z<low+10]
    if len(toe)<5:
        raise ValueError("No visible hoof")
    hoof=np.median(toe,axis=0)
    hoof[2]=low+5
    def band(height,estimate):
        slab=points[(np.abs(z-height)<5)&(np.abs(y-estimate)<32)]
        if len(slab)<3:
            return np.array([14*side,estimate,height])
        return np.array([*np.median(slab[:,:2],axis=0),height])
    ankle=band(low+15,hoof[1])
    knee=band(max(41,low+25),ankle[1]+(ankle[1]-hoof[1]))
    above=band(min(55,knee[2]+10),knee[1]+(knee[1]-ankle[1])*.35)
    if front:
        upper=np.array([12*side,-47.,87.])
    else:
        upper=np.array([12*side,47.,90.])
    bend=.46*above+.54*upper
    bend[2]=67.
    chain=np.stack([upper,bend,knee,ankle,hoof])
    chain[:,1]+=origin
    return chain


def team_tracks(base):
    """Expand an observed gallop into the eight tracks visible on the double team."""
    # Measured in the original x4 coordinates relative to the single-horse
    # gait. The fore and hind pairs have different spacing in the sheet.
    delta=np.array([[-48.,0.,-48.,-48.],[48.,48.,48.,0.]])
    team=np.tile(base,(1,2,1,1))
    team[:,:,:,0]+=delta.ravel()[None,:,None]
    return team[:,[0,7,2,3,4,5,6,1]]


def trajectories(clouds,name):
    if name=="scythed_chariot":
        # Use the phase-matched single horse as a kinematic prior. Both animals
        # are then fitted independently to the target's 32 views at each step.
        from refine_shape import prepare
        _,seq,_,reference,*_=prepare("chariot",lambda _:None,True)
        if seq.period!=len(clouds):raise ValueError("Incompatible team cycle")
        return team_tracks(trajectories(reference,"chariot"))
    samples=np.array([[observe(pts,OFFSETS[name],side,front)
                       for side in (1,-1) for front in (True,False)] for pts in clouds])
    # Suppress single bad measurements (e.g. the far hoof behind a wheel).
    smooth=gaussian_filter1d(samples,1.05,axis=0,mode="wrap")
    samples=smooth+np.clip(samples-smooth,-3.,3.)
    tracks=gaussian_filter1d(samples,.59,axis=0,mode="wrap")
    # Keep bone lengths fixed even though the observed cross-sections
    # can move along the limb. Anchor the foot and correct toward the body.
    delta=np.diff(tracks,axis=2)
    lengths=np.median(np.linalg.norm(delta,axis=-1),axis=0)
    lengths=(lengths[:2]+lengths[2:])*.5
    delta=normalized(delta)*np.tile(lengths,(2,1))[...,None]
    for k in (3,2,1,0):
        tracks[:,:,k]=tracks[:,:,k+1]-delta[:,:,k]
    return tracks


def horse_weights(v,f,chain):
    a,b,c=f.T
    a,b=np.r_[a,b,c],np.r_[b,c,a]
    graph=csr_matrix((np.linalg.norm(v[a]-v[b],axis=1),(a,b)),shape=(len(v),len(v)))
    seeds=cKDTree(v).query(chain[:,-1])[1]
    if len(set(seeds))!=len(chain): raise ValueError("Merged feet in bind pose")
    geodesic=dijkstra(graph,directed=False,indices=seeds).T
    segments=np.diff(chain,axis=1)
    rel=v[:,None,None]-chain[None,:,:4]
    alpha=np.clip((rel*segments).sum(-1)/(segments**2).sum(-1),0,1)
    dist=np.linalg.norm(rel-segments*alpha[...,None],axis=-1)
    leg=(geodesic+dist.min(2)).argmin(axis=1)
    row=np.arange(len(v))
    seg=dist[row,leg].argmin(axis=1)
    lengths=np.linalg.norm(segments,axis=-1)
    marks=lengths.cumsum(1)[leg]
    along=marks[row,seg]-lengths[leg,seg]*(1-alpha[row,leg,seg])
    def ramp(x):
        x=np.clip(x,0,1)
        return x*x*(3-2*x)
    joint=ramp(.5+(along[:,None]-marks[:,:3])/np.array([24,17,14]))
    weights=-np.diff(np.column_stack([np.ones(len(v)),joint,np.zeros(len(v))]),axis=1)
    strength=ramp((79-v[:,2])/32)*ramp((24-dist[row,leg,seg])/11)*np.isfinite(geodesic.min(1))
    ids=leg[:,None]*4+np.arange(4)
    return ids,weights,strength


def transforms(tracks,bind):
    direction=normalized(np.diff(tracks,axis=2))
    left=normalized(np.cross(direction,[1.,0,0]))
    axes=np.stack((np.cross(left,direction),left,direction),axis=-1).reshape(len(tracks),-1,3,3)
    world=axes@axes[bind].transpose(0,2,1)
    positions=tracks[:,:,:4].reshape(len(tracks),-1,3)
    tips=tracks[bind,:,1:].reshape(-1,3)
    return positions[bind],tips,world,positions