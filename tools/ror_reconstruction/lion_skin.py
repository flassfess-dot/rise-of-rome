"""Anatomical landmarks and skin binding for the 30-pose lion walk. Units are sprite pixels."""
import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

COUNT=30
BIND=19


def smooth(a,sig):
    return gaussian_filter1d(a,sig,axis=0,mode="wrap")


def tail_line(v):
    # Sort samples by geodesic distance from the rump. The tail tip turns
    # back towards the animal at the end of the swing.
    x,y,z=v.T
    branch=v[(y>55)&(z>np.maximum(8,59-(y-60)*1.25))]
    root=branch[(branch[:,1]<61)&(branch[:,2]>65)]
    start=np.median(root,0)
    branch=np.vstack([start,branch])
    tree=cKDTree(branch)
    graph=tree.sparse_distance_matrix(tree,11,output_type="coo_matrix")
    dist=sparse.csgraph.dijkstra(graph.tocsr(),indices=0,directed=False)
    keep=np.isfinite(dist)
    dist=dist[keep]
    data=branch[keep]
    t=np.linspace(0,dist.max()-3,14)
    w=np.exp(-.5*((t[:,None]-dist)/4.3)**2)
    result=(w@data)/w.sum(1,keepdims=True)
    result[0]=start
    return result

# In the side cameras trace elbow, wrist, palm and toe, and stifle, hock,
# hind paw and toe. These sparse seeds disambiguate crossing limbs. The 3D
# optimiser refines every joint independently from all cameras and phases.
FORE=np.array([
 [0,-23,38,-42,14,-52,5,-62,3],
 [2,-19,38,-33,14,-41,5,-51,3],
 [4,-15,38,-22,14,-27,5,-37,3],
 [6,-11,39,-14,14,-16,5,-26,3],
 [8,-6,40,-9,14,-6,5,-16,3],
 [10,-4,40,-4,14,2,5,-8,3],
 [12,-6,41,-2,16,6,6,-3,3],
 [14,-9,40,-3,17,5,8,2,3],
 [16,-12,39,-14,16,-6,9,0,4],
 [18,-20,38,-29,17,-24,9,-17,4],
 [19,-24,37,-36,17,-31,9,-24,4],
 [20,-29,37,-44,17,-41,10,-35,4],
 [22,-40,35,-66,18,-68,11,-66,4],
 [23,-45,35,-72,17,-79,10,-80,4],
 [24,-47,34,-74,15,-83,9,-88,3],
 [25,-46,34,-73,14,-81,6,-90,3],
 [26,-42,34,-65,13,-75,5,-84,3],
 [28,-33,36,-53,13,-63,5,-73,3],
 [30,-23,38,-42,14,-52,5,-62,3]])
HIND=np.array([
 [0,39,44,68,31,71,7,60,4],
 [2,43,43,71,31,78,9,70,4],
 [4,43,43,68,31,79,11,82,5],
 [6,39,43,58,33,57,12,65,6],
 [8,31,45,46,34,36,19,40,9],
 [10,23,46,36,31,18,19,18,10],
 [12,16,45,26,29,8,15,-4,14],
 [14,12,44,23,27,5,10,-7,11],
 [15,11,43,23,26,5,7,-6,7],
 [16,13,42,26,25,6,6,-4,5],
 [18,19,42,33,25,16,6,6,4],
 [19,22,42,37,26,21,6,11,4],
 [20,24,42,41,26,25,6,15,4],
 [22,29,42,48,29,34,6,24,4],
 [24,32,42,53,30,43,6,33,4],
 [26,35,43,58,31,52,6,42,4],
 [28,37,44,63,31,61,6,51,4],
 [30,39,44,68,31,71,7,60,4]])


def landmarks(hulls):
    names,parents,starts,ends=[],[],[],[]
    def bone(name,parent,p,q):
        names.append(name)
        parents.append(parent)
        starts.append(p)
        ends.append(q)
        return len(names)-1
    def trunk(y,z):
        points=[]
        for cloud in hulls:
            block=cloud[(abs(cloud[:,1]-y)<4)&(cloud[:,2]>z-16)]
            x=np.quantile(block[:,0],[.05,.95]).mean()
            points.append([x,y,np.quantile(block[:,2],.91)])
        result=smooth(np.array(points),1.25)
        result[:,2]+=z-result[:,2].mean()
        return result
    pelvis=trunk(38,67)
    back=trunk(13,66)
    neck=trunk(-24,69)
    mane=trunk(-53,76)
    snout=trunk(-92,80)
    root=bone("Pelvis",-1,pelvis,back)
    spine=bone("Spine",root,back,neck)
    chest=bone("Chest",spine,neck,mane)
    bone("Head",chest,mane,snout)
    for sign,side in ((-1,"R"),(1,"L")):
        t=(np.arange(COUNT)+(15 if sign==1 else 0))%COUNT
        for fore,table in ((True,FORE),(False,HIND)):
            yz=CubicSpline(table[:,0],table[:,1:],bc_type="periodic")(t).reshape(COUNT,4,2)
            if fore:
                ext=10+4*np.cos(2*np.pi*(t-28)/30)
                lateral=np.stack([15+np.zeros(COUNT),ext+2,ext,ext],axis=1)
                seed=neck.copy()
                seed[:,0]=seed[:,0]*.63+sign*15
                seed[:,1]=-35-6*np.cos(2*np.pi*(t-24)/30)
                seed[:,2]-=8
                parent=chest
                labels=("UpperArm","Forearm","Carpus","FrontPaw")
            else:
                lateral=np.broadcast_to([15,17,17,17],(COUNT,4))
                seed=pelvis.copy()
                seed[:,0]=seed[:,0]*.35+sign*14
                seed[:,1]-=2
                parent=root
                labels=("Thigh","Shin","Hock","HindPaw")
            path=np.concatenate([sign*lateral[:,:,None],yz],axis=2)
            for k,label in enumerate(labels):
                tip=path[:,k]
                parent=bone(label+"."+side,parent,seed,tip)
                seed=tip
    line=smooth(np.stack([tail_line(v) for v in hulls]),.58)
    parent=root
    for j in range(line.shape[1]-1):
        parent=bone(f"Tail.{j+1:02}",parent,line[:,j],line[:,j+1])
    return names,parents,np.stack(starts,axis=1),np.stack(ends,axis=1)


def initial_rotation(starts,ends):
    # Minimal twist on each limb. The toes flex about the transverse axis.
    v=ends-starts
    v/=np.linalg.norm(v,axis=-1,keepdims=True)
    axis=np.cross(v[BIND],v)
    length=np.linalg.norm(axis,axis=-1)
    angle=np.arctan2(length,(v[BIND]*v).sum(-1))
    vec=axis*(angle/np.maximum(length,1.e-9))[...,None]
    return Rotation.from_rotvec(vec.reshape(-1,3)).as_matrix().reshape(*v.shape[:2],3,3)


def influences(v,f,joints,tips):
    # Assign joints on the welded geometry, before remapping UV seams.
    # Seeds from connected regions keep neighbouring paws from sharing weights.
    n=len(v)
    e=np.vstack((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]))
    adj=sparse.csr_matrix((np.ones(len(e)),e.T),shape=(n,n))
    adj=(adj+adj.T).astype(bool).astype(float)
    x,y,z=v.T
    nearest=np.full(n,-1)
    leg=z<32
    _,labels=sparse.csgraph.connected_components(adj[leg][:,leg])
    subset=np.flatnonzero(leg)
    paws=[]
    for j in (4,8,12,16):
        k=labels[np.argmin(np.linalg.norm(v[leg]-joints[j+3],axis=1))]
        ids=subset[labels==k]
        nearest[ids]=j
        paws.append(ids[z[ids]<13])
    if len(set(nearest[nearest>=0]))!=4:
        raise ValueError("Check paw separation")
    delta=tips-joints
    u=((v[:,None]-joints)*delta).sum(-1)/np.square(delta).sum(-1)
    projection=joints+delta*np.clip(u,.05,.95)[...,None]
    dist=np.linalg.norm(v[:,None]-projection,axis=-1)
    # Compensate for varying radii of the torso, thighs and lower legs.
    dist[:,:4]-=[8,10,9,12]
    dist[z<36,:4]+=20
    dist[:,20:]+=np.maximum(0,(67-y[:,None])*.6)
    for j in (4,8,12,16):
        sign=-1 if j<12 else 1
        dist[:,j:j+4]+=np.maximum(0,4-sign*x[:,None])*1.9
        dist[:,j]-=5 if j%8==0 else 2
        dist[:,j:j+4]+=np.maximum(z[:,None]-52,0)*.77
        dist[(nearest!=-1)&(nearest!=j),j:j+4]+=110
        dist[nearest==j,j:j+4]-=50
    w=np.exp(-(dist-dist.min(1,keepdims=True))/1.8)
    w/=w.sum(1,keepdims=True)
    avg=sparse.diags(1./np.asarray(adj.sum(1)).ravel())@adj
    radius=np.clip((z-10)/35,0,1)
    rate=(.21+.75*radius)[:,None]
    rate[y>66]=.23
    for i in range(32):
        w+=(avg@w-w)*rate
    ids=np.argsort(-w,axis=1)[:,:4]
    wt=np.take_along_axis(w,ids,axis=1)
    wt[wt<.002]=0
    wt/=wt.sum(1,keepdims=True)
    return ids,wt,paws
