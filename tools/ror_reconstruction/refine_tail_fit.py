"""Fit one continuous, skinned replacement for the end of the horse tail on the standard chariot."""
import argparse
from dataclasses import replace
import time
import numpy as np
import torch
import trimesh

from night_worker import save,sha
from refine_cart_views import light,project,gpu,Kernels
from refine_correct import corrections
from refine_fit import Skin
from refine_impact import sweep
from refine_pitch_fit import evaluate,confirm
from refine_polish import load_surface
from refine_silhouette_fit import read
from refine_source import ASSETS,discover,output_folder,PixelCentre
from refine_subframe import affine
from refine_tail_ring import ORIGIN,B,trim,collar,stitch
from refine_contours import distance_images,edge_faces
from scipy import ndimage as ndi



def clearance(k,p,part,role,old):
    # Signed free space in tail coordinates between the two hind legs and the wall.
    origin=[30.,-17.,0.]
    camera=gpu(np.column_stack([B,origin-B@ORIGIN]))
    labels=role[old]
    space=[]
    for front in (True,False):
        live=labels=="Horse" if front else np.isin(labels,["Body","Deck","Frame"])
        mask=np.zeros(p.shape[1],bool)
        mask[:len(labels)]=live
        tri=gpu(part[mask[part].all(1)],torch.int32)
        cam=camera.clone()
        if not front:cam[2]*=-1.
        _,buf=project(k,p,tri,cam[None],74)
        space.append((buf[:,0,:,:61].view(torch.float32)-2048.).cpu().numpy())
    z=np.arange(-33,13)[:,None,None]
    data=[]
    for floor,back in zip(*space):
        inside=(z>floor)&(z<-back)
        dist=ndi.distance_transform_edt(inside)-ndi.distance_transform_edt(~inside)
        data.append(dist-np.sign(dist)*.5)
    return gpu(np.stack(data))[:,None]


def volume_sample(data,local):
    grid=local*local.new_tensor([2/60.,2/73.,2/45.])+local.new_tensor([0.,-1.-34/73.,-1.+66/45.])
    return torch.nn.functional.grid_sample(data,grid[:,None,None],align_corners=True,padding_mode="border")[:,0,0,0]


class Target:
    def __init__(self,k,p,G,part,old,rgba,cam):
        self.k=k
        n=len(old)
        self.faces=gpu(G,torch.int32)
        edges=edge_faces(np.vstack([part,G+n]))
        self.edges=gpu(edges[edges[:,:2].min(1)>=n]-n,torch.int32)
        self.edges=self.edges[self.edges.min(1).values>=0].contiguous()
        s=128
        c=cam.copy()
        c[:,0,3]-=44
        c[:,1,3]-=40
        self.cams=gpu(c)
        alpha=np.ascontiguousarray(rgba[:,:,40:40+s,44:44+s,3])
        self.sdf=torch.empty(alpha.shape,device="cuda")
        distance_images(k,alpha.reshape(-1,s,s),self.sdf.view(-1,s,s))
        _,self.buf=project(k,p,gpu(part,torch.int32),self.cams,s)
        self.n=n

    @torch.no_grad()
    def pressure(self,x,fine,priority=None):
        t,d,s,_=self.sdf.shape
        n=x.shape[1]
        z=self.buf.clone()
        projected=torch.empty((t,d,n,3),device=x.device)
        self.k.call("project",n,d,t,x.contiguous(),self.cams,projected,n)
        self.k.call("depth",len(self.faces),d,t,projected,self.faces,z,n,len(self.faces),s)
        grad=torch.zeros_like(x)
        extra=() if priority is None else (priority,)
        self.k.call("contour_priority" if extra else "contour",len(self.edges),d,t,projected,self.edges,
            self.cams,z,self.sdf,grad,n,len(self.edges),s,3.,float(fine),*extra)
        errors=((z!=0)!=(self.sdf<0)).sum((2,3))
        return grad/d,errors

class Rays:
    """Distance to the silhouette and darkness of valid, unobstructed target pixels."""
    def __init__(self,guide,rgba,k):
        self.cams=guide.cams
        im=rgba[:,:,40:168,44:172]
        mask=dark(im)
        tone=torch.empty_like(guide.sdf)
        distance_images(k,(mask.reshape(-1,128,128)*255).astype(np.uint8),tone.view(-1,128,128))
        self.raw=torch.stack([guide.sdf,tone,guide.buf.view(torch.float32)-2048.],2).flatten(0,1)
    def loss(self,p):
        rays=p[:,None]@self.cams[:,:,:3].transpose(1,2)+self.cams[:,:,3][None,:,None]
        points=rays[...,:2].flatten(0,1).unsqueeze(1)*(2./127.)-1.
        samples=torch.nn.functional.grid_sample(self.raw,points,align_corners=True)
        a,d,z=samples.reshape(len(p),32,3,-1).unbind(2)
        visible=(z.detach()<rays[:,:,:,2].detach()+.1)
        # Discard hidden colour samples but enforce free background in every view.
        presence=torch.nn.functional.relu(a-.05)
        colour=(d.clamp(-.35,5.)*visible).sum(1)/visible.sum(1).clamp_min(3.)
        return presence.mean(1)*5.+presence.amax(1)*.52+colour*.32

def dark(rgb):
    return (rgb[...,3]>127)&(rgb[...,1]<60)&(rgb[...,2]<46)&(rgb[...,0]<105)


def swatch(frames,cam):
    # The exposed vertical part seen at rest, between the legs and the near shaft.
    xyz=np.stack(np.meshgrid(np.arange(-17,18),np.arange(-7,-2),[80,74,68,62],indexing="ij"),-1).reshape(-1,3)
    x,y,_=np.einsum("nj,dij->idn",np.column_stack([xyz,np.ones(len(xyz))]),cam)
    d=np.arange(32)[:,None]
    a=frames[:,d,np.rint(y).astype(int),np.rint(x).astype(int)]
    hair=dark(a)
    allow=((a[...,3]>127).sum(1)>=31)&(hair.sum(1)>=14)
    width=allow.sum(1)/20.
    inside=allow[:,None,:]&hair&(abs(xyz[:,0])<=4)
    if not inside.any():raise ValueError("No unobstructed colour observations")
    colours=np.percentile(a[...,:3][inside],[15,50,85],axis=0)
    return dict(colours=colours.tolist(),samples=int(inside.sum()),support=int(allow.sum()),
                frames=len(frames),width=np.percentile(width,[25,50,75]).tolist())


def evidence(unit,cams,catalog):
    from refine_actions import Clip
    records=read(output_folder(catalog,"actions")/"catalog.json")["files"]
    summary={}
    for act in ("idle","attack"):
        clip=Clip(next(r for r in records if r["name"]==unit.name and r["action"]==act),unit)
        if clip.period!=45:raise ValueError("Unexpected action length")
        frames=np.array([[np.asarray(clip.crop(d,i,(-56,-116),(112,112))) for d in range(32)] for i in range(clip.period)])
        c=cams.copy()
        c[:,0,3]-=52
        c[:,1,3]-=48
        data=swatch(frames,c)
        if data["support"]<1000:raise ValueError("Insufficient independent views")
        summary[act]=dict(data,source=clip.row["file"],sha256=clip.row["sha256"])
    return summary

N=32
S=np.array([28.,31.,34.,37.,40.,43.,46.,49.,52.,55.,58.,61.,64.,67.,70.,72.,74.])


def start(observed,t=45):
    w=np.cos(4*np.pi*(np.arange(t)-15.)/45.)[:,None]
    node=np.array([28,34,40,46,52,58,64,70,74,76])
    def at(row):return np.interp(np.r_[S,76],node,row)[None,:]
    bend=at([0,.1,.25,.49,.8,1.,1.,1.,1.,1.])
    roof=at([-.5,.2,-.25,-2.,-4.1,-4.75,-5.7,-8,-10.7,-12.1])
    floor=at([-12,-11,-10.1,-10.9,-11.5,-12.6,-14,-15.1,-14.5,-12.1])
    # Cross-view widths are biased low in the presence of the vehicle. Use
    # the upper quartile of the two well-exposed actions only as a weak prior.
    radius=np.clip(np.mean([info["width"][2] for info in observed.values()])/2.,7.,12.)
    rx=at([11.6,radius,8.2,6.5,5.1,4.7,4.9,5.1,3.4,0.])
    cx=-.75+bend*1.35*np.cos(2*np.pi*(np.arange(t)[:,None]-11)/45.)
    tip=at([0,0,.03,.08,.19,.28,.44,.74,.9,1.])
    long=np.r_[S,76]-(1+w)*4.25*np.linspace(0,1,len(S)+1)
    cx=cx+tip*(w-1.)*(1.75-.55*np.cos(2*np.pi*(np.arange(t)[:,None]-5)/45.))
    lo=floor+(w-1.)*3.1*bend+tip*(5.0*w+.65)
    hi=roof+(w-1.)*3.1*bend+tip*(5.0*w+.65)
    return np.stack([cx,long,(hi+lo)/2,np.broadcast_to(rx,cx.shape),(hi-lo)/2],-1)


def curves(raw,base):
    # Optimise one trajectory shared by all cameras. Two radii keep the lock oval.
    from torch.nn import functional as fn
    time=(raw+.5*raw.roll(1,0)+.5*raw.roll(-1,0))*.5
    k=len(base[0])
    shift=fn.interpolate(time.transpose(1,2),size=k,mode="linear",align_corners=True).transpose(1,2)
    shift=shift*torch.linspace(0.,2.,k,device=raw.device).clamp_max(1.)[None,:,None]
    x,s,u,r,h=(base+shift).unbind(-1)
    w=shift[:,:,1]
    s=base[:,:,1]+w[:,-1:]*torch.linspace(0.,1.,k,device=raw.device)
    tail=base[:,:,3]>0
    return torch.stack([x,s,u,torch.where(tail,r.clamp_min(1.7),0.),torch.where(tail,h.clamp_min(1.1),0.)],2)


def surface(c,n):
    cx,s,u,xr,r=c[:,:-1,:,None].unbind(2)
    a=2*torch.pi*torch.arange(n,device=c.device)/n
    strand=1.+(.05+.07*(s-28.)/48.)*(torch.sin(5*a)+.25*torch.sin(9*a))
    theta=a+.11*torch.sin(2*a)
    x=cx-xr*torch.sin(theta)*strand
    z=u-r*torch.cos(theta)*strand
    v=torch.stack([x,s.expand_as(x),z],-1).view(len(c),-1,3)
    return torch.cat([v,c[:,-1:,:3]],1)


def solve(rays,guide,table,initial,field,weights,section,n,truth,steps,log):
    # Reconstruct the animated geometry from the shared controls inside the fit.
    w=gpu(weights)
    proj=w@gpu(np.linalg.pinv(weights))
    R=field[...,:3]
    inv=torch.linalg.inv(R)
    local=gpu(B)
    origin=gpu(ORIGIN)
    def world(current):
        v=surface(current,n)@local+origin
        desired=(inv@(v-field[...,3])[...,None])[...,0]
        return (R@corrections(proj,desired)[...,None])[...,0]+field[...,3]
    fixed=section.detach()
    raw=torch.zeros((len(initial),7,5),device=R.device,requires_grad=True)
    opt=torch.optim.Adam([raw],lr=.16,betas=(.86,.985))
    start=gpu(initial)
    best=None
    priority=torch.ones_like(truth,dtype=torch.float32)
    for i in range(steps+1):
        frac=i/steps
        opt.param_groups[0]["lr"]=.179*(1.-frac)**1.42+.002
        opt.zero_grad()
        c=curves(raw,start)
        p=world(c)
        local_points=(p-origin)@local.T
        xyz=torch.cat([fixed,p],1)
        grad,err=guide.pressure(xyz,min(3.96,frac*3.1+.36),priority)
        gain=truth-err
        priority=.65*priority+.35*(1.+((3.-gain.float())*.9).clamp(0,24))
        gap=volume_sample(table,local_points)
        lag=c-start
        jerk=lag.roll(1,0)+lag.roll(-1,0)-2*lag
        smooth=lag[:,2:]+lag[:,:-2]-2.*lag[:,1:-1]
        loss=(grad.detach()*xyz).sum()
        evidence=rays.loss(p)
        loss=loss+(.143-.07*frac)*evidence.sum()
        loss=loss+6.*torch.relu(1.36-gap).square().sum()
        loss=loss+.018*lag.square().sum()+1.65*jerk.square().sum()+2.3*smooth.square().sum()
        loss=loss+.28*lag[:,-2:,:3].square().sum()+1.1*(lag[:,-1]-lag[:,-3]).square().sum()+1.8*torch.relu(lag[:,1:,2].diff(dim=1).abs()-1.6).square().sum()
        if i%10==0 or i==steps:
            cost=int(gain.sum())-max(0,1.05-float(gap.min().detach()))*16000-8*float((-gain).relu().sum())-30*int((gain<0).sum())
            if best is None or cost>best[0]:best=(cost,c.detach().cpu().numpy(),i)
            if i%40==0 or i==steps:
                log("step",i,"gain",int(gain.sum()),"worse",int((gain<0).sum()),int(gain.min()),"gap",round(float(gap.min().detach()),3),
                    "largest",round(float(lag.abs().max().detach()),2),"best",best[2])
        if i==steps:break
        loss.backward()
        opt.step()
    return best[1]


def pose(pack,sk,ring,c):
    v=pack["base"]
    pts=pack["points"]
    # Preserve the exact cut location in every posed section up to cubic time projection.
    goal=surface(gpu(c),N).cpu().numpy()@B+ORIGIN
    base=goal.mean(0)
    verts=np.vstack([v[ring.old],ring.section(v),base])
    anchor=np.argmin(np.linalg.norm(v-[-2.8,2.4,71.2],axis=1))
    seam=np.where(ring.weight[:,0]<.5,ring.cut[:,0],ring.cut[:,1])
    ids=np.r_[ring.old,seam,np.full(len(base),anchor)]
    skin=replace(sk,ids=sk.ids[ids],weights=sk.weights[ids])
    field=affine(skin,1)
    i=len(ring.old)
    mat=field[:,i:]
    target=gpu(np.concatenate([ring.section(pts),goal],axis=1))
    inv=torch.linalg.solve(mat[...,:3],(target-mat[...,3])[...,None])[...,0]
    delta=inv-gpu(verts[i:])
    q=torch.cat([gpu(pack["shape"][:,ring.old]),corrections(gpu(np.linalg.pinv(pack["weights"])),delta)],1)
    p=evaluate(field,gpu(verts),gpu(pack["weights"]),q)
    return verts,skin,q,p


def run(src,dest,seq,catalog,steps):
    start_time=time.monotonic()
    def log(*a):print(src.name,round(time.monotonic()-start_time,1),*a,flush=True)
    rec=read(src/"result.json")
    if src.name!="chariot" or seq.period!=45 or any(sha(src/f)!=h for f,h in rec["files"].items()):
        raise ValueError("Check chariot source")
    o=seq.orbit
    mesh=load_surface(output_folder(rec["rig"],src.name),o.meters_per_pixel)
    with np.load(src/"correction.npz") as packed:pack=dict(packed)
    if not np.array_equal(pack["base"],mesh.vertices):raise ValueError("Unexpected surface")
    role=np.load(src/"standing.npz")["roles"]
    sk=Skin.load(src/"skin.npz")
    ring=trim(mesh.vertices,mesh.faces,role,24.53)
    part,_,_=collar(mesh.faces,ring)
    g=stitch(ring.fraction,N,len(S))
    x,y=np.int32(np.array(o.anchor)+.5)-[108,164]
    cams=np.stack([np.column_stack([o.basis(d,30),[*np.subtract(o.anchor,[x,y]),0]]) for d in range(32)])
    dest.mkdir(exist_ok=False,parents=True)
    evidence_data=evidence(seq.unit,cams,catalog)
    log("additional action support",evidence_data)
    rgba=np.stack([[np.asarray(seq.frame(d,t))[y:y+216,x:x+216] for d in range(32)] for t in range(seq.period)])
    k=Kernels()
    initial=start(evidence_data)
    _,temp,_,p=pose(pack,sk,ring,initial)
    guide=Target(k,p,g,part,ring.old,rgba,cams)
    _,z=project(k,gpu(pack["points"]),gpu(mesh.faces,torch.int32),guide.cams,128)
    errors=((guide.sdf<0)!=(z!=0)).sum((2,3))
    del z
    fixed=clearance(k,p,part,role,ring.old)
    offset=len(ring.old)+len(ring.cut)
    field=affine(temp,1)[:,offset:].contiguous()
    log("observations ready")
    fit=solve(Rays(guide,rgba,k),guide,fixed,initial,field,pack["weights"],p[:,len(ring.old):offset],N,errors,steps,log)
    v,skin,q,points=pose(pack,sk,ring,fit)
    faces=np.vstack([part,g+len(ring.old)])
    surface_mesh=trimesh.Trimesh(v,faces,process=False)
    if (not surface_mesh.is_volume or surface_mesh.area_faces.min()<1.e-6 or
            not np.array_equal(q[:,:len(ring.old)].cpu().numpy(),pack["shape"][:,ring.old])):
        raise ValueError("Invalid replacement")
    actual=points.cpu().numpy()
    change=np.ptp(actual[:,-1],axis=0)
    if change[2]<8:raise ValueError("Tip failed to lift")
    log("tip excursion",change)
    np.savez(dest/"brush.npz",profile=fit,ring=ring.cut,cut=ring.weight,old=ring.old,
             patch=g,source=mesh.faces,schedule=pack["weights"])
    np.savez(dest/"surface.npz",v=v,f=faces)
    np.savez(dest/"correction.npz",base=v,points=actual,shape=q.cpu().numpy(),scale=pack["scale"],weights=pack["weights"])
    skin.save(dest/"skin.npz")
    hits=sweep(k,surface_mesh,skin,q.cpu().numpy(),128)
    conflict,times,proof=confirm(surface_mesh,skin,q.cpu().numpy(),hits,skin.names.index("Detail.Frame"))
    if len(conflict):raise ValueError("Tail contact "+str(conflict[:4]))
    log("motion checked",45*128)
    save(dest/"fit.json",dict(parent=src.parent.name,source=sha(src/"result.json"),additional=evidence_data,
         walk=sha(seq.unit.sheet),steps=steps,excursion=change.tolist(),verify=times,separation=proof,
         samples=45*128,files={p.name:sha(p) for p in dest.glob("*.npz")}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("parent","catalog","output"):parser.add_argument(key)
    parser.add_argument("--steps",type=int,default=275)
    args=parser.parse_args()
    light()
    unit=discover(ASSETS)["chariot"]
    run(output_folder(args.parent,unit.name),output_folder(args.output,unit.name),PixelCentre(unit),args.catalog,args.steps)