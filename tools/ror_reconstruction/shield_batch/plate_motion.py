"""Transfer the cyclic observed motion to articulated links and the shield."""
from scipy import sparse
from scipy.ndimage import maximum_filter1d
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from plate_solid import settings,read_mesh,ARM,FIST,PLATE,CUT,ramp
from refine_shield_pose import links

def field(query,source,displacement):
    # A continuous displacement field avoids opening UV seams at the boolean cut.
    src=source[::17]
    H=cKDTree(src)
    ids=H.query(query)[1]
    result=[]
    for block,nearest in zip(np.array_split(query,6),np.array_split(ids,6)):
        coo=cKDTree(block).sparse_distance_matrix(H,.537,output_type='coo_matrix')
        weights=(1-(coo.data/.537)**2)**4
        k=sparse.csr_matrix((weights,(coo.row,coo.col)),shape=coo.shape)
        norm=np.asarray(k.sum(axis=1)).ravel()
        dx=displacement[:,::17]
        values=(k@dx.transpose(1,0,2).reshape(len(src),-1))/np.maximum(norm[:,None],1.e-7)
        values=values.reshape(len(block),-1,3).transpose(1,0,2)
        values[:,norm<1.e-7]=dx[:,nearest[norm<1.e-7]]
        result.append(values)
    return np.concatenate(result,axis=1)


def solve(name,span=.155):
    a=settings(name)
    m=np.load(a.dest/'parts.npz')
    orig=np.load(a.dest/'observed.npz')['q']
    selected=np.load(a.dest/'chosen.npz')['tracked']
    base,n,f0,*_=read_mesh(a.path)
    v,f,t=m['v'],m['f'],m['types']
    plate_ids=np.arange(int(m['split']),len(v))
    body=np.arange(int(m['split']))
    limb=np.unique(f[(t>=ARM)&(t<PLATE)])
    hand=np.unique(f[(t>=FIST)&(t<PLATE)])
    cap=np.unique(f[(t>=CUT)&(t<ARM)])
    old=np.unique(f[t<CUT])
    dist,j=cKDTree(base).query(v)
    near=cKDTree(v[cap]).query(v)[0]
    near[dist>1.e-7]=0
    anchors=old[dist[old]<1.e-7]
    near_shape=cKDTree(v[cap]).query(v[anchors])[0]
    anchors=anchors[near_shape<.42]
    patch=body[near[body]<.345]
    q=v+orig[:,j]-base[j]
    with_cache=a.dest/'field.npz'
    if (with_cache.is_file() and 'rest' in np.load(with_cache)
            and np.array_equal(np.load(with_cache)['rest'],v) and np.array_equal(np.load(with_cache)['patch'],patch)):
        dx=np.load(with_cache)['dx']
    else:
        dx=field(np.vstack([v[patch],a.S,a.E]),v[anchors],orig[:,j[anchors]]-base[j[anchors]])
        np.savez(with_cache,dx=dx,patch=patch,rest=v)
    w=ramp(near[patch]/span)[None,:,None]
    q[:,patch]=w*q[:,patch]+(1-w)*(v[patch]+dx[:,:-2])
    s=a.S+dx[:,-2]
    selected_v=np.unique(f0[selected])
    c,rot=a.track(base[selected_v],orig[:,selected_v])
    c=gaussian_filter1d(c,.75,axis=0,mode="wrap")
    rot=Rotation.from_rotvec(gaussian_filter1d(Rotation.from_matrix(rot@a.r.T).as_rotvec(),.77,
                                             axis=0,mode="wrap")).as_matrix()@a.r
    r3=rot@a.r.T
    rest=v.copy()
    if a.sling:
        offset=np.zeros(len(q))
    else:
        torso_ids=np.setdiff1d(body,limb)
        local=(q[:,torso_ids]-c[:,None])@rot
        radius,surface=a.profile(local[:,:,0],local[:,:,1])
        depth=surface-local[:,:,2]-a.th
        gap=np.min(np.where(radius<=1.018,depth,10),axis=1)
        offset=gaussian_filter1d(maximum_filter1d(np.maximum(.012-gap,0),3,mode="wrap"),.77,mode="wrap")
        offset=np.maximum(offset,.01-gap)
        c+=rot[:,:,2]*offset[:,None]

    handcentre=c+rot[:,:,2]*a.handle
    e=a.E+.41*(handcentre-a.H)+.59*(s-a.S)
    # The bent arm follows both the torso and the hand. Forearm and upper arm have
    # their own channels. Wrist and rigid plate share the grip frame.
    rots=np.stack([links(a.E-a.S,e-s),links(a.H-a.E,handcentre-e),r3,r3],axis=1)
    pivots=np.array([a.S,a.E,a.H,a.c])
    centres=np.stack([s,e,handcentre,c],axis=1)
    trans=centres-(rots@pivots[...,None])[...,0]
    def pose(b,idx):
        return v[idx]@rots[:,b].transpose(0,2,1)+trans[:,b,None]
    bone=np.full(len(v),-1,dtype=int)
    if a.sling:
        attach=(1-ramp(near[patch]/span))*ramp((v[patch,0]-.077)/.191)
        p0=v[patch]+orig[:,j[patch]]-base[j[patch]]
        q[:,patch]=p0*(1-attach[None,:,None])+pose(2,patch)*attach[None,:,None]
        bone[patch[attach>.53]]=2
    else:
        s0=np.linalg.norm(v[limb]-a.S,axis=1)
        h0=np.linalg.norm(v[limb]-a.H,axis=1)
        along=s0/(s0+h0)
        anchor=ramp(cKDTree(v[cap]).query(v[limb])[0]/.086)
        for b,lo,width in [(0,.045,.30),(1,.33,.32),(2,.6,.20)]:
            alpha=(ramp((along-lo)/width)*anchor)[None,:,None]
            q[:,limb]+=alpha*(pose(b,limb)-q[:,limb])
        q[:,hand]=pose(2,hand)
        bone[limb]=(along>.5).astype(int)+(along>.76)
        bone[hand]=2
    q[:,plate_ids]=pose(3,plate_ids)
    bone[plate_ids]=3
    return dict(q=q,rots=rots,trans=trans,pivots=pivots,bone=bone,nearest=j,
             near=near,centres=centres,offset=offset,rest=rest)
