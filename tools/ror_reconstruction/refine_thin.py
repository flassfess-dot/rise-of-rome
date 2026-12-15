"""Reconstruct persistent narrow straight features in world space from multiple projections."""
import numpy as np
from scipy import ndimage as ndi

from refine_shape import prepare,volume,ROOT
from night_worker import save


def evidence(seq,lib,phase,angle=30,step=.86):
    o=seq.orbit
    masks=seq.masks(phase)>127
    near=np.stack([ndi.maximum_filter(m,size=3) for m in masks])
    narrow=np.stack([m & ~ndi.binary_opening(m,structure=np.ones((3,3))) for m in masks])
    dense=np.stack([ndi.maximum_filter(m,size=3) for m in narrow])
    # A thin surface can fall between voxel samples. Use generous support,
    # then require independent evidence of a narrow line in multiple views.
    raw,origin=volume(lib,o,near.astype(np.uint8)*255,angle,step,misses=2)
    xyz=np.argwhere(raw)[:,::-1].astype(np.float32)*step+origin
    hits=np.zeros(len(xyz),int)
    full=np.zeros_like(hits)
    for d in range(32):
        u,v=np.rint(xyz@o.basis(d,angle)[:2].T+o.anchor).astype(int).T
        u,v=np.clip(u,0,o.canvas_size-1),np.clip(v,0,o.canvas_size-1)
        hits+=dense[d,v,u]
        full+=masks[d,v,u]
    keep=(hits>=6)&(full>=18)
    return xyz[keep],hits[keep],narrow,masks


def candidate(seq,lib,phase,debug=False):
    xyz,hits,lines,masks=evidence(seq,lib,phase)
    if len(xyz)<20:return None
    if debug:print("evidence",len(xyz),hits.max())
    rng=np.random.default_rng(42)
    a,b=xyz[rng.choice(len(xyz),size=(2,1200),p=hits**2/(hits**2).sum())]
    norm=np.linalg.norm(a-b,axis=-1)
    valid=(norm>=70)&(np.abs(a[:,2]-b[:,2])<.62*norm)
    if not valid.any():return None
    start=a[valid]
    axis=(a[valid]-b[valid])/norm[valid,None]
    votes=[]
    for base,direction in zip(start,axis):
        rel=xyz-base
        dist=np.linalg.norm(rel-np.outer(rel@direction,direction),axis=1)
        votes.append((hits[dist<1.6]**2).sum())
    win=np.argmax(votes)
    c=start[win]
    axis=axis[win]
    for tol in (2.,1.4,1.1):
        rel=xyz-c
        dist=np.linalg.norm(rel-np.outer(rel@axis,axis),axis=1)
        w=(dist<tol)*hits**2
        c=np.average(xyz,weights=w,axis=0)
        axis=np.linalg.eigh(np.cov(xyz.T,aweights=w))[1][:,-1]
        axis*=np.sign(axis[0])
    valid=(dist<1.35)
    t=(xyz[valid]-c)@axis
    ends=np.percentile(t,[1,99])
    endpts=c+ends[:,None]*axis
    if debug:
        print(phase,'length',round(np.diff(ends).item(),1),'ends',np.round(endpts,1).tolist(),
              'evidence',valid.sum(),round(hits[valid].mean(),1),flush=True)
    return endpts



def recover(seq,lib,tick):
    paths=[]
    for p in range(seq.period):
        end=candidate(seq,lib,p)
        if end is None: raise ValueError(f"No persistent feature in phase {p}")
        paths.append(end)
        if not p%10:
            tick([p,end.round(1).tolist()])
    paths=np.array(paths)
    if np.max(np.linalg.norm(paths-np.roll(paths,1,axis=0),axis=-1))>12:
        raise ValueError("Discontinuous line track")
    paths=ndi.gaussian_filter1d(paths,.56,axis=0,mode="wrap")
    length=np.linalg.norm(paths[:,1]-paths[:,0],axis=1)
    centre=paths.mean(1)
    axis=(paths[:,1]-paths[:,0])/length[:,None]
    return np.stack([centre-axis*np.median(length)/2,centre+axis*np.median(length)/2],axis=1)


def path_data(seq,lib,dest,tick):
    cache=dest/"line.npy"
    if not cache.is_file():
        paths=recover(seq,lib,tick)
        np.save(cache,paths)
    return np.load(cache)




def edge_samples(seq,p,endpoints):
    basis=np.stack([seq.orbit.basis(d,30)[:2] for d in range(32)])
    masks=seq.masks(p)>127
    selected=[]
    for d,frame in enumerate(masks):
        a,b=endpoints@basis[d].T+seq.orbit.anchor
        axis=b-a
        length=np.linalg.norm(axis)
        if length<25:continue
        axis/=length
        slab=ndi.binary_opening(frame,structure=np.ones((3,3)))
        y,x=np.where(~ndi.maximum_filter(slab,size=5))
        u,v=x-a[0],y-a[1]
        along=u*axis[0]+v*axis[1]
        across=u*axis[1]-v*axis[0]
        area=(np.abs(across)<1.9)&(along>3)&(along<length-3)
        idx=along[area,None]/length
        normal=np.array([axis[1],-axis[0]])@basis[d]
        planes=np.column_stack([(1-idx)*normal,idx*normal])
        selected.append(np.column_stack([planes,across[area],frame[y[area],x[area]]]))
    return np.vstack(selected)


def calibrate(seq,paths,tick):
    from scipy.optimize import least_squares
    samples=[edge_samples(seq,p,x) for p,x in enumerate(paths)]
    result=[]
    for data in samples:
        matrix,across,target=data[:,:6],data[:,6],data[:,7]
        sign=target*2.-1
        def residual(q):
            dist=abs(across-matrix@q[:6])
            return np.r_[np.maximum(0,(dist-q[6])*sign+.073),q[:6]*.42,(q[6]-.5)*1.5]
        sol=least_squares(residual,[0.]*6+[.5],loss="soft_l1",f_scale=.1,max_nfev=22)
        result.append(sol.x)
    result=np.stack(result)
    shifted=paths+result[:,:6].reshape(paths.shape)
    radius=np.median(result[:,6])
    tick(("measured diameter",round(radius*2,4)))
    if not .25<radius<1.:raise ValueError("Unreliable diameter")
    lengths=np.linalg.norm(shifted[:,1]-shifted[:,0],axis=1)
    centres=shifted.mean(1)
    vectors=(shifted[:,1]-shifted[:,0])*np.median(lengths)/lengths[:,None]/2
    new=np.stack([centres-vectors,centres+vectors],axis=1)
    offset=(new-paths).reshape(len(paths),6)
    for r in (.4,radius,radius+.025,radius+.05):
        hits,total,union=0,0,0
        for d,q in zip(samples,offset):
            draw=abs(d[:,6]-d[:,:6]@q)<r
            target=d[:,7]>0
            hits+=(draw&target).sum()
            total+=target.sum()
            union+=(draw|target).sum()
        tick(("estimated",r,hits/total,hits/union))
    return new,float(radius)


def axial_frame(track):
    from refine_legs import normalized
    z=normalized(track[:,1]-track[:,0])
    x=normalized(np.cross(z,[0.,0.,1.]))
    return np.stack([x,np.cross(z,x),z],axis=-1)


def add_line(mesh,skin,track,pose,radius):
    import trimesh
    anchor=track.mean(1)
    axes=axial_frame(track)
    rest=axes[pose]
    rotation=axes@rest.T
    length=np.linalg.norm(track[pose,1]-track[pose,0])
    matrix=np.eye(4)
    matrix[:3,:3]=rest
    matrix[:3,3]=anchor[pose]
    # Short triangles keep the contact solver local on very long lines.
    n=12
    rings=max(2,int(length/2)+1)
    theta=np.arange(n)*2*np.pi/n
    v=[[radius*np.cos(t),radius*np.sin(t),z] for z in np.linspace(-length/2,length/2,rings) for t in theta]
    v.extend([[0,0,-length/2],[0,0,length/2]])
    f=[]
    for i in range(n):
        j=(i+1)%n
        for k in range(rings-1):
            a,b=k*n+i,k*n+j
            f.extend([[a,b,b+n],[a,b+n,a+n]])
        f.extend([[rings*n,j,i],[rings*n+1,(rings-1)*n+i,(rings-1)*n+j]])
    detail=trimesh.Trimesh(v,f,process=False).apply_transform(matrix)
    if not detail.is_volume:raise ValueError("Invalid feature")
    idx=len(skin.names)
    skin.names.append("Detail.01")
    skin.parents.append(0)
    skin.joints=np.vstack([skin.joints,anchor[pose]])
    skin.tips=np.vstack([skin.tips,track[pose,1]])
    skin.ids=np.vstack([skin.ids,np.tile([idx,0,0,0],(len(detail.vertices),1))])
    skin.weights=np.vstack([skin.weights,np.tile([1.,0,0,0],(len(detail.vertices),1))])
    skin.world=np.concatenate([skin.world,rotation[:,None]],axis=1)
    skin.pos=np.concatenate([skin.pos,anchor[:,None]],axis=1)
    return trimesh.util.concatenate([mesh,detail]),skin


def detail_region(original,start,end):
    """Same narrow evaluation region for fitting, scoring and retention checks."""
    axis=end-start
    length=np.linalg.norm(axis)
    if length<25:return np.zeros_like(original,dtype=bool)
    yy,xx=np.indices(original.shape)
    u,v=xx-start[0],yy-start[1]
    along=(u*axis[0]+v*axis[1])/length
    across=(u*axis[1]-v*axis[0])/length
    wide=ndi.binary_opening(original,structure=np.ones((3,3)))
    return (np.abs(across)<1.9)&(along>3)&(along<length-3)&~ndi.maximum_filter(wide,size=5)


def evaluate(lib,seq,track,previous,new):
    from night_review import playback, pairs
    results=[]
    for src in [previous,new]:
        replay=playback(src/"walk.glb")
        hits,total,union=0,0,0
        for d in range(32):
            basis=seq.orbit.basis(d,30)[:2]
            for p,(x,y) in enumerate(pairs(lib,seq,replay,30,d)):
                original=np.asarray(x.getchannel("A"))>127
                mod=np.asarray(y.getchannel("A"))>127
                area=detail_region(original,*(track[p]@basis.T+seq.orbit.anchor))
                hits+=int((original&mod&area).sum())
                total+=int((original&area).sum())
                union+=int(((original|mod)&area).sum())
        results.append(dict(pixels=total,hits=hits,recall=hits/max(total,1),iou=hits/max(union,1)))
    return results


class LineClearance:
    """Keep the original surface outside of the swept narrow feature."""
    def __init__(self,body,track,radius):
        from refine_contours import gpu
        import torch
        a,b,c=np.array(body.faces).T
        edges=np.unique(np.sort(np.column_stack([np.r_[a,b,c],np.r_[b,c,a]]),axis=1),axis=0)
        self.edges=gpu(edges,torch.long)
        self.f=gpu(body.faces,torch.long)
        self.n=len(body.vertices)
        self.axis=gpu(track[:,1]-track[:,0])
        self.origin=gpu(track[:,0])
        self.r=radius
        self.length=self.axis.norm(dim=-1,keepdim=True)
        self.direction=self.axis/self.length

    def __call__(self,xyz):
        import torch
        verts=xyz[:,:self.n]
        a,b=self.edges.T
        pts=torch.cat((verts,(verts[:,a]+verts[:,b])*.5,verts[:,self.f].mean(2)),dim=1)
        rel=pts-self.origin[:,None]
        axial=(rel*self.direction[:,None]).sum(2)
        radial=(rel-self.direction[:,None]*axial[:,:,None]).norm(dim=2)
        # Approximate the support distance at triangle centres and edge
        # midpoints where a string could pass through a large triangle.
        cap=torch.maximum(-axial,axial-self.length)
        signed=torch.maximum(radial-self.r,cap)
        gap=(.20-signed).relu()
        # At each end maintain a close connection to the supporting surface.
        nearest=(rel[:,:self.n].norm(dim=2).amin(1),
                 (rel[:,:self.n]-self.axis[:,None]).norm(dim=2).amin(1))
        attachment=sum((d-.55).relu().square().sum() for d in nearest)
        return gap.square().sum()*1.8+attachment*.6


def continuation(src,dest,mesh,skin,seq,optimize):
    """Preserve the measured trajectory and the scoring region between passes."""
    import json
    import trimesh
    paths=np.load(src/"line-fit.npy")
    meta=json.loads((src/"detail.json").read_bytes())
    joint=skin.names.index("Detail.01")
    item=skin.ids[:,0]==joint
    n=int((~item).sum())
    if not item[n:].all() or item[:n].any() or not (skin.weights[item,0]>.9999).all():
        raise ValueError("Expected the rigid component after the body")
    if len(paths)!=seq.period or np.any(np.ptp(item[mesh.faces].astype(int),axis=1)):
        raise ValueError("Incompatible motion or topology")
    span=np.linalg.norm(paths[:,1]-paths[:,0],axis=1)
    if not np.allclose(paths.mean(1),skin.pos[:,joint],rtol=0.,atol=.001):
        raise ValueError("The feature path has changed")
    a,b=skin.points(mesh.vertices)[:, -2:].transpose(1,0,2)
    if max(np.abs(a-paths[:,0]).max(),np.abs(b-paths[:,1]).max())>.001:
        raise ValueError("The feature no longer matches the original path")
    np.save(dest/"line-fit.npy",paths)
    save(dest/"feature.json",dict(joint="Detail.01",vertices=len(item)-n,
                meters_per_pixel=seq.orbit.meters_per_pixel,length=float(span.mean())))
    guard=None
    if optimize:
        body=trimesh.Trimesh(mesh.vertices[:n],mesh.faces[~item[mesh.faces[:,0]]],process=False)
        clearance=LineClearance(body,paths,meta["radius"])
        guard=lambda xyz:12.*clearance(xyz)
    return dict(paths=paths,**meta),guard


def trial(name,version,steps=270):
    from refine_fit import fit
    from refine_shape import clean_surface
    from refine_export import export
    from refine_tune import optimize
    import torch,time
    torch.set_num_threads(1)
    start=time.monotonic()
    def tick(msg):
        print(name,round(time.monotonic()-start,1),msg,flush=True)
    from refine_source import output_folder
    dest=output_folder(version,name)
    if (dest/"report.json").is_file():raise FileExistsError(dest)
    dest.mkdir(exist_ok=True,parents=True)
    unit,seq,lib,clouds,bind,ang,step,prev=prepare(name,tick,True)
    paths=path_data(seq,lib,dest,tick)
    paths,radius=calibrate(seq,paths,tick)
    np.save(dest/"line-fit.npy",paths)
    a,b=paths[bind]
    axis=(b-a)/np.linalg.norm(b-a)
    def remove(pts):
        dist=(pts-a)@axis
        radial=np.linalg.norm(pts-a-np.outer(dist,axis),axis=1)
        return (dist>-.35)&(dist<np.linalg.norm(b-a)+.35)&(radial<1.85)
    m=clean_surface(lib,seq,bind,ang,step*.6,exclude=remove)
    skin=fit(unit,m,clouds,bind,tick)
    guard=LineClearance(m,paths,radius*1.024)
    m,skin=add_line(m,skin,paths,bind,radius*1.024)
    m,skin,history=optimize(seq,m,skin,ang,tick,steps,clearance=guard)
    np.savez(dest/"surface.npz",v=m.vertices,f=m.faces)
    skin.save(dest/"skin.npz")
    save(dest/"history.json",history)
    export(unit,seq,lib,ang,bind,m,skin,prev,dest,tick)
    region=evaluate(lib,seq,paths,prev,dest)
    tick(region)
    save(dest/"detail.json",dict(radius=radius*1.024,before=region[0],after=region[1]))


if __name__=="__main__":
    import argparse,os
    from night_worker import throttle
    device=os.environ.get("CUDA_VISIBLE_DEVICES")
    throttle(2)
    if device is None:
        os.environ.pop("CUDA_VISIBLE_DEVICES",None)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"]=device
    parser=argparse.ArgumentParser()
    parser.add_argument("names",nargs="+")
    parser.add_argument("--version",required=True)
    parser.add_argument("--steps",type=int,default=270)
    args=parser.parse_args()
    for name in args.names:
        trial(name,args.version,args.steps)