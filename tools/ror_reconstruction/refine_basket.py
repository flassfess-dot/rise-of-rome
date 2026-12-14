"""Identify the moving basket independently from the legs on the three matched walk sheets."""
import os
import time
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh

from refine_shape import prepare,clean_surface,reduce_closed,volume
from refine_source import output_folder
from refine_fit import fit
from night_worker import save,throttle
from refine_carried import SUPPORTED


def local_surface():
    """Closed hollow tapered bowl with a continuous rim and one arched handle."""
    from skimage.measure import marching_cubes
    dz,dy,dx=np.mgrid[-54:52,-52:53,-52:53].astype(np.float32)*.5
    rho=np.hypot(dx,dy)
    radius=np.interp(dz,[-23,-21,-17,-5,0],[12.,15.,17.,21.6,22.])
    outer=np.maximum.reduce([rho-radius,-23-dz,dz])
    cavity=np.maximum(-20.-dz,rho-radius+1.65)
    wall=np.maximum(outer,-cavity)
    rim=np.hypot(rho-21.75,dz+.35)-1.3
    hoop=np.maximum(np.hypot(np.hypot(dy,dz)-21.8,dx)-1.42,-dz-1.6)
    sdf=np.minimum.reduce([wall,rim,hoop])
    v,f,_,_=marching_cubes(sdf.astype(np.float32),0.,allow_degenerate=False)
    m=trimesh.Trimesh(v[:,::-1]*.5+[-26.,-26.,-27.],f,process=True)
    m.fix_normals()
    trimesh.smoothing.filter_taubin(m,lamb=.45,nu=.48,iterations=6)
    m=reduce_closed(m,5200)
    if not m.is_volume or m.body_count!=1 or m.euler_number!=0:
        raise ValueError("The opening under the handle was lost")
    return m


def transform(angles):
    # Positive yaw turns the long direction of the handle towards the outer side.
    return Rotation.from_euler("zyx",[-angles[2],angles[1],angles[0]]).as_matrix()


def ellipse_samples():
    azimuth=np.linspace(-np.pi,np.pi,36,endpoint=False)
    outer=np.vstack([np.column_stack([r*np.cos(azimuth),r*np.sin(azimuth),np.full(36,z)])
                     for z,r in [(-23,12.),(-20,15.),(-14,18.),(-7,20.5),(-1,22.7),(0.,22.8)]])
    phi=np.linspace(.05,np.pi-.05,40)
    arc=np.column_stack([np.zeros_like(phi),21.8*np.cos(phi),21.8*np.sin(phi)])
    return outer,arc


def initial(points):
    """Estimate the rim centres and tilts from the exposed outer silhouette."""
    arr=[]
    for p in points:
        q=p[(p[:,0]>25)&(p[:,2]<65)]
        far=q[q[:,0]>np.percentile(q[:,0],85)]
        bottom=q[q[:,2]<np.percentile(q[:,2],5)]
        y=(np.percentile(q[:,1],1)+np.percentile(q[:,1],99))*.5
        if y<-18:y=np.median(far[:,1])
        x=np.percentile(q[:,0],99.7)-22.5
        z=np.percentile(far[:,2],83)
        arr.append([x,y,z,np.median(bottom[:,1]),np.median(bottom[:,0])])
    arr=ndi.gaussian_filter1d(arr,1.15,axis=0,mode="wrap")
    center=arr[:,:3].copy()
    center[:,2]=np.clip(center[:,2],45,57)
    angles=np.clip((arr[:,3]-center[:,1])/38.,-.39,.39)
    return center,angles


def fit_paths(clouds):
    from scipy.optimize import least_squares
    outer,arc=ellipse_samples()
    center,rx=initial(clouds)
    result=[]
    for n,(c,ang,pts) in enumerate(zip(center,rx,clouds)):
        # Closest surface measurements on the exposed side are reliable. The
        # inner side and the portion hidden by the wrist do not vote here.
        q=pts[(pts[:,0]>20)&(pts[:,2]<77)]
        tree=cKDTree(q)
        a=np.r_[c,ang,-.06]
        def residual(v):
            points=outer@transform(np.r_[v[3:],0.]).T+v[:3]
            distance=tree.query(points)[0]
            cut=np.clip((points[:,0]-24)/4,0.,1.)
            return np.r_[cut*distance,.5*(v[:3]-c),6.*(v[3:]-a[3:])]
        v=least_squares(residual,a,loss="soft_l1",f_scale=2.,max_nfev=18,
                        bounds=(a-[5,8,7,.37,.28],a+[5,8,7,.37,.28])).x
        probes=np.linspace(-np.pi/2,np.pi/2,120,endpoint=False)
        weighted=[]
        for heading in probes:
            xyz=arc@transform(np.r_[v[3:],heading]).T+v[:3]
            dist=tree.query(xyz)[0]
            weighted.append(np.mean(np.minimum(dist,6.)**2))
        result.append([*v,probes[np.argmin(weighted)]])
    result=np.array(result)
    # The handle is symmetric under a half-turn. Resolve phase aliasing on
    # the loop so a noisy observation never makes the basket spin.
    angle=np.angle(np.exp(2j*result[:,-1]))/2
    smooth=ndi.gaussian_filter1d(angle,2.,mode="wrap")
    result[:,-1]=smooth+np.clip(angle-smooth,-.13,.13)
    result=ndi.gaussian_filter1d(result,.85,axis=0,mode="wrap")
    return result[:,:3],np.array([transform(a) for a in result[:,3:]])


def grip_radius(points):
    x,y,z=points.T
    return np.hypot(x,np.hypot(y,z)-21.8)


def separate(clouds,auxiliary,lib,seq,guide,bind,ang,step,centers,axes):
    """Use a second walk with the same leg trajectories to mask only the overlap region."""
    grip=centers+axes[:,:,2]*21.8
    def area(x):
        return (x[:,0]>-1.)&(x[:,2]<65.)&(x[:,2]>13.)
    def false_handle(x,frame):
        # The hand reaches the top of the arch. The false sheet below and
        # on either side is not part of the forearm.
        side=(x[:,0]>18.)&(x[:,2]<80.)
        rel=x[side]-grip[frame]
        rel[:,2]*=.74
        result=side.copy()
        result[side]=np.linalg.norm(rel,axis=1)>8.
        return result
    targets=[]
    for frame,(p,g) in enumerate(zip(clouds,auxiliary)):
        keep=~area(p)
        affected=np.flatnonzero(~keep)
        keep[affected]=cKDTree(g).query(p[affected])[0]<2.7
        # Supply lower-leg measurements on the side hidden by the moving load.
        add=g[area(g)&(g[:,0]<19.)]
        keep&=~false_handle(p,frame)
        targets.append(np.vstack([p[keep],add]))
    fine=step*.6
    support,origin=volume(lib,guide.orbit,guide.masks(bind),ang,fine)
    support=ndi.maximum_filter(support,7)
    def exclude(pts):
        region=area(pts)
        ids=np.rint((pts[region]-origin)/fine).astype(int)[:,::-1]
        ids=np.clip(ids,0,np.array(support.shape)-1)
        res=region.copy()
        res[region]=(support[tuple(ids.T)]==0)|(pts[region,0]>20.)
        local=(pts-centers[bind])@axes[bind]
        # Cut an opening around the measured arch *before* extracting the
        # hand surface. An intact volume cannot close around a separate loop.
        slot=(local[:,2]>10)&(grip_radius(local)<2.57)
        return res|false_handle(pts,bind)|slot
    mesh=clean_surface(lib,seq,bind,ang,fine,budget=22500,exclude=exclude)
    parts=[q for q in mesh.split(only_watertight=False,repair=False) if q.volume>18]
    mesh=trimesh.util.concatenate(parts)
    if not mesh.is_volume:raise ValueError("Body was not closed")
    return mesh,targets


def add_basket(body,rig,local,centers,axes,bind):
    pivot=centers[bind]
    xyz=local.vertices@axes[bind].T+pivot
    item=trimesh.Trimesh(xyz,local.faces,process=False)
    i=len(rig.names)
    # The grasp follows the same rigid control as the handle. Transfer over a
    # short distance toward the wrist, retaining the upper-arm influences.
    patch=(body.vertices-pivot)@axes[bind]
    distance=grip_radius(patch)
    mask=(distance<7.5)&(patch[:,2]>12)
    alpha=np.clip((7.5-distance[mask])/4.0,0.,1.)
    alpha=alpha*alpha*(3-2*alpha)
    weights=np.column_stack([alpha,rig.weights[mask]*(1-alpha[:,None])])
    joints=np.column_stack([np.full(len(alpha),i),rig.ids[mask]])
    top=np.argsort(-weights,axis=1)[:,:4]
    w=np.take_along_axis(weights,top,axis=1)
    rig.weights[mask]=w/w.sum(axis=1,keepdims=True)
    rig.ids[mask]=np.take_along_axis(joints,top,axis=1)
    rig.names.append("Basket")
    rig.parents.append(0)
    rig.joints=np.vstack([rig.joints,pivot])
    rig.tips=np.vstack([rig.tips,pivot+axes[bind,:,2]*21.8])
    rig.world=np.concatenate([rig.world,(axes@axes[bind].T)[:,None]],axis=1)
    rig.pos=np.concatenate([rig.pos,centers[:,None]],axis=1)
    rig.ids=np.vstack([rig.ids,np.tile([i,0,0,0],(len(xyz),1))])
    rig.weights=np.vstack([rig.weights,np.tile([1.,0.,0.,0.],(len(xyz),1))])
    return trimesh.util.concatenate([body,item]),rig


class RigidSupport:
    """A low-cost barrier for the moving basin and an attachment at the palm."""
    def __init__(self,body,item,center,axis):
        from refine_contours import gpu
        import torch
        self.n=len(body.vertices)
        basis=np.column_stack([item.vertices,np.ones(len(item.vertices))])
        self.affine=gpu(np.linalg.pinv(basis))
        self.basis=gpu(basis)
        edges=body.edges_unique
        self.edges=gpu(edges[np.max(body.vertices[edges,0],axis=1)>7],torch.long)
        tip=center+axis[:,2]*21.8
        candidates=(body.vertices[:,0]>19.)&(body.vertices[:,2]>62)
        if not candidates.any():raise ValueError("No hand near expected handle")
        self.tip=gpu(tip)
        self.pick=int(np.argmin(np.linalg.norm(body.vertices-tip,axis=1)+1000*(~candidates)))
        self.axis=gpu(axis)
        self.center=gpu(center)

    def project(self,shape):
        # Project the learned changes onto one affine transformation of the
        # entire basket. Opposite sides of the thin shell cannot cross.
        import torch
        item=self.basis@(self.affine@shape[self.n:])
        return torch.cat((shape[:self.n],item),0)

    def __call__(self,xyz):
        import torch
        affine=self.affine@xyz[:,self.n:]
        center=self.center@affine[:,:3]+affine[:,3]
        axes=self.axis.T@affine[:,:3]
        a,b=self.edges.T
        pts=torch.cat((xyz[:,:self.n],.5*(xyz[:,a]+xyz[:,b])),1)
        local=(pts-center[:,None])@torch.linalg.inv_ex(axes)[0]
        x,y,z=local.unbind(-1)
        radius=23.65+.30*z
        overlap=torch.minimum(torch.minimum(z+23.65,1.48-z),radius-torch.sqrt(x*x+y*y+.00001)).relu()
        top=self.tip@affine[:,:3]+affine[:,3]
        gap=(top-xyz[:,self.pick]).norm(dim=1)
        # Keep the grip nearby while avoiding a deep overlap.
        axial=torch.sqrt(y*y+z*z+1.e-6)
        handle=torch.sqrt((axial-21.8).square()+x*x+1.e-6)
        contact=torch.minimum(z+1.6,1.79-handle).relu()
        return 2.8*overlap.square().sum()+6.0*contact.square().sum()+2.3*(gap-1.92).square().sum()


def solve(name,version,steps,polish,review):
    import torch
    from refine_tune import optimize
    from refine_export import export
    from refine_subframe import repair
    t=time.monotonic()
    def tick(v):print(name,round(time.monotonic()-t,1),v,flush=True)
    dest=output_folder(version,name)
    if (dest/"report.json").is_file():raise FileExistsError(dest)
    dest.mkdir(parents=True,exist_ok=True)
    unit,seq,lib,clouds,bind,ang,step,prev=prepare(name,tick,True)
    _,guide,_,aux,_,_,_,_=prepare("villager_farmer",tick,True)
    if len(aux)!=seq.period or len(aux)!=45:raise ValueError("Mismatched cycles")
    centers,axes=fit_paths(clouds)
    tick(("initial",np.round(centers[::6],1).tolist(),np.round(axes[::6,:,1],2).tolist()))
    local=local_surface()
    body,targets=separate(clouds,aux,lib,seq,guide,bind,ang,step,centers,axes)
    tick(("surface",len(body.faces),body.euler_number,body.body_count,local.euler_number))
    rig=fit(unit,body,targets,bind,tick)
    m,rig=add_basket(body,rig,local,centers,axes,bind)
    support=RigidSupport(body,trimesh.Trimesh(m.vertices[len(body.vertices):],local.faces,process=False),centers[bind],axes[bind])
    tick(("wrist",body.vertices[support.pick].round(1).tolist()))
    m,rig,history=optimize(seq,m,rig,ang,tick,steps,shape_filter=support.project,clearance=support)
    save(dest/"coarse.json",history)
    if polish:
        m,rig,history=optimize(seq,m,rig,ang,tick,polish,shape_filter=support.project,clearance=support,polish=True)
    m,contacts=repair(m,rig,tick)
    from refine_fair import finish
    m,rig,details=finish(m,rig,tick,protected=[support.pick])
    save(dest/"fair.json",details)
    save(dest/"contacts.json",contacts)
    save(dest/"history.json",history)
    np.savez(dest/"surface.npz",v=m.vertices,f=m.faces)
    rig.save(dest/"skin.npz")
    save(dest/"basket.json",dict(body_vertices=len(body.vertices),palm=support.pick,body_faces=len(body.faces),meters_per_pixel=seq.orbit.meters_per_pixel,
         basket_vertices=len(local.vertices),source=guide.manifest(),joint=rig.names[-1]))
    if review:
        torch.cuda.empty_cache()
        export(unit,seq,lib,ang,bind,m,rig,prev,dest,tick)


if __name__=="__main__":
    import argparse
    import torch
    device=os.environ.get("CUDA_VISIBLE_DEVICES")
    throttle(2)
    if device is None:os.environ.pop("CUDA_VISIBLE_DEVICES",None)
    else:os.environ["CUDA_VISIBLE_DEVICES"]=device
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument("names",nargs="+",choices=SUPPORTED)
    parser.add_argument("--version",required=True)
    parser.add_argument("--steps",type=int,default=325)
    parser.add_argument("--polish",type=int,default=185)
    parser.add_argument("--export",action="store_true")
    args=parser.parse_args()
    for name in args.names:solve(name,args.version,args.steps,args.polish,args.export)