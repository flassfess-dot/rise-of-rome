"""Calibrate the hind left stride from a related rig, then fit the actual archer sprites."""
import argparse
from dataclasses import replace
from types import SimpleNamespace
import time
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra,laplacian
from scipy.spatial.transform import Rotation
import torch

from night_worker import save,sha
from refine_cart_views import light,project,gpu,Kernels
from refine_contact import Contact
from refine_contours import edge_faces,distance_images
from refine_correct import corrections,schedule
from refine_fit import Skin
from refine_guard_correct import triangle_ratios
from refine_hoof_glb import chain_ids
from refine_pitch_fit import evaluate
from refine_polish import load_surface
from refine_silhouette_fit import read
from refine_source import discover,ASSETS,PixelCentre,output_folder
from refine_subframe import affine
from refine_tail_fit import Target


def window():
    t=np.arange(45)
    mix=np.minimum(np.clip((t-20.)/7.,0,1),np.clip((43.-t)/6.,0,1))
    return mix*mix*(3-2*mix)


def guide(sk,donor,amount):
    """Align the foot to the first 20 undisturbed keys. Solve the chain from the tip back."""
    chain=chain_ids(sk)
    if not np.array_equal(chain,chain_ids(donor)) or len(amount)!=45 or np.any((amount<0)|(amount>1)):
        raise ValueError("Check rig and mixing weights")
    s=replace(sk,world=sk.world.copy(),pos=sk.pos.copy())
    for j in chain:
        ref=Rotation.from_matrix(donor.world[:20,j].transpose(0,2,1)@sk.world[:20,j]).mean().as_matrix()
        delta=Rotation.from_matrix(donor.world[:,j]@ref@sk.world[:,j].transpose(0,2,1)).as_rotvec()
        s.world[:,j]=Rotation.from_rotvec(delta*amount[:,None]).as_matrix()@sk.world[:,j]
    hoof=chain[-1]
    diff=(donor.world[:20,hoof].transpose(0,2,1)@(sk.pos[:20,hoof]-donor.pos[:20,hoof])[...,None])[...,0].mean(0)
    goal=donor.pos[:,hoof]+(donor.world[:,hoof]@diff[:,None])[...,0]
    s.pos[:,hoof]=(1.-amount[:,None])*sk.pos[:,hoof]+amount[:,None]*goal
    for j in chain[:0:-1]:
        i=sk.parents[j]
        s.pos[:,i]=s.pos[:,j]-(s.world[:,i]@(sk.joints[j]-sk.joints[i])[:,None])[...,0]
    for j in chain:
        s.pos[amount==0,j]=sk.pos[amount==0,j]
        s.world[amount==0,j]=sk.world[amount==0,j]
    return s


def reach(v,f):
    """Measure distance along the surface so correction cannot jump to the opposite leg."""
    anchor=np.argmin(np.linalg.norm(v-[16,-48,1],axis=1))
    seg=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
    dist=np.linalg.norm(v[seg[:,0]]-v[seg[:,1]],axis=1)
    graph=csr_matrix((dist,seg.T),shape=(len(v),len(v)))
    return dijkstra(graph,directed=False,indices=anchor)


def ramp(a,b,t):
    x=np.clip((t-a)/(b-a),0.,1.)
    return x**2*(3.-2*x)


def desired(sk,s,base,target,D,lo=8,hi=74):
    """Fall off towards the pelvis without duplicating any donor surfaces."""
    hoof=chain_ids(sk)[-1]
    m=(D<14)
    b=base[:,m].mean(1)
    end=target[:,m].mean(1).cpu().numpy()
    mat=s.world[:,hoof]@sk.world[:,hoof].transpose(0,2,1)
    axis=Rotation.from_matrix(mat).as_rotvec()
    ids=np.flatnonzero(D<hi)
    fade=ramp(hi,lo,D[ids])[None,:,None]
    s1=ramp(hi-4,10,D[ids])[None,:,None]
    rot=Rotation.from_rotvec((axis[:,None]*s1).reshape(-1,3)).as_matrix().reshape(len(b),-1,3,3)
    original=base[:,ids]
    to=(rot@(original-b[:,None])[...,None])[...,0]+b[:,None]+(end-b)[:,None]*fade
    t=gpu(base.copy())
    t[:,ids]=gpu(to)
    return t


def rotation(rv):
    # The two coefficients in Rodrigues' formula are regular at angle zero.
    x,y,z=rv.unbind(-1)
    o=torch.zeros_like(z)
    cross=torch.stack([o,-z,y,z,o,-x,-y,x,o],-1).view(*rv.shape[:-1],3,3)
    phi=rv.norm(dim=-1)[...,None,None]/torch.pi
    return torch.eye(3,device=rv.device)+torch.sinc(phi)*cross+.5*torch.sinc(.5*phi).square()*(cross@cross)


class Leg:
    def __init__(self,sk,v,f,pack,chain,base):
        weights=np.stack([(sk.weights*(sk.ids==j)).sum(1) for j in chain],1)
        active=weights.sum(1)>0
        self.sel=active
        self.ft=f[active[f].any(1)]
        self.ids,remap=np.unique(self.ft,return_inverse=True)
        self.faces=gpu(remap.reshape(-1,3),torch.long)
        ed=edge_faces(f)[:,:2]
        self.edges=gpu(np.searchsorted(self.ids,ed[active[ed].any(1)]),torch.long)
        self.core=gpu(weights[self.ids])
        self.t=chain
        self.rest=gpu(v[self.ids])
        self.original=gpu(base[:,self.ids])
        delta=gpu(pack["weights"])@gpu(pack["shape"][:,self.ids]).flatten(1)
        self.local=(self.rest+delta.view(len(base),-1,3))[:,None]-gpu(sk.joints[chain])[:,None]
        self.lengths=gpu(np.diff(sk.joints[chain],axis=0))
        self.old=gpu(sk.world[:,chain])
        self.anchor=gpu(sk.pos[:,chain])
        self.start=self.skin(self.old,self.anchor)

    def skin(self,r,t):
        xyz=self.local@r.transpose(-1,-2)+t[:,:,None]
        return (xyz*self.core.T[:,:,None]).sum(1)

    def pose(self,axis,offset):
        world=rotation(axis)@self.old
        vec=(world[:,:-1]@self.lengths[None,:,:,None])[...,0]
        upper=self.anchor[:,0]+offset
        joint=torch.cat([upper[:,None],upper[:,None]+vec.cumsum(1)],1)
        return self.original+self.skin(world,joint)-self.start,world,joint

    def export(self,sk,r,t,active):
        s=replace(sk,world=sk.world.copy(),pos=sk.pos.copy())
        ids=np.ix_(active,self.t)
        s.world[ids]=r.detach().cpu().numpy()[active]
        s.pos[ids]=t.detach().cpu().numpy()[active]
        return s

    def lengths_at(self,x):
        a,b=self.edges.T
        return (x[:,a]-x[:,b]).norm(dim=-1)

    def normal(self,x):
        i,j,k=self.faces.T
        return torch.linalg.cross(x[:,j]-x[:,i],x[:,k]-x[:,i])


def mate(leg,sk,aim,mix,steps,log):
    """Match the whole shank with a free hip and fixed distances between successive joints."""
    weight=gpu(mix)
    control=torch.zeros(len(mix),15,device="cuda",requires_grad=True)
    opt=torch.optim.Adam([control],lr=.05)
    goal=aim[:,leg.ids]
    old=leg.original
    pre=leg.lengths_at(old).clamp_min(.01)
    normal=leg.normal(old)
    axis=normal/normal.square().sum(-1,keepdim=True).clamp_min(1.e-10)
    norm=leg.lengths_at(leg.rest[None])
    for it in range(steps+1):
        frac=it/steps
        opt.param_groups[0]["lr"]=.142*(1.-frac)**1.4+.001
        opt.zero_grad()
        c=(control*.5+.25*control.roll(1,0)+.25*control.roll(-1,0))*weight[:,None]
        rot=c[:,:12].reshape(-1,4,3)*.153
        shift=c[:,12:]*2.7
        x,r,t=leg.pose(rot,shift)
        gap=(x-goal).square().sum(2)
        dist=leg.lengths_at(x)
        ratio=dist/pre
        area=(leg.normal(x)*axis).sum(2)
        smooth=c.roll(1,0)+c.roll(-1,0)-2.*c
        stretch=(ratio-1.).square().mean(1)
        excess=torch.relu(abs(ratio-1.)-.3)
        fold=torch.relu(.54-area)
        strain=(torch.relu(dist-1.42*norm)-torch.relu(pre-1.42*norm)).relu()
        loss=gap.mean(1).sum()+.009*shift.square().sum()+.16*rot.square().sum()+.07*smooth.square().sum()
        loss=loss+4.*stretch.sum()+.004*strain.square().sum()
        loss=loss+.013*excess.square().sum()+.024*fold.square().sum()
        if it%200==0 or it==steps:
            log("rig",it,"gap",float(gap.max().detach()**.5),"area",float(area.detach().min()),
                "ratio",float(ratio.detach().min()),float(ratio.detach().max()),"shift",float(shift.detach().norm(dim=1).max()))
        if it==steps:break
        loss.backward()
        opt.step()
    return leg.export(sk,r,t,mix>0)


class Region(Target):
    """Contour forces on a moving patch including occlusion from all frozen triangles."""
    def __init__(self,k,x,f,live,rgba,cams):
        self.k=k
        local=live[f].any(1)
        self.ids,remap=np.unique(f[local],return_inverse=True)
        self.faces=gpu(remap.reshape(-1,3),torch.int32)
        edges=edge_faces(f)
        edges=edges[live[edges[:,:2]].any(1)]
        if not np.all(np.isin(edges,self.ids)):raise ValueError("Bad edges")
        self.edges=gpu(np.searchsorted(self.ids,edges),torch.int32)
        size=rgba.shape[2]
        self.cams=gpu(cams)
        alpha=np.ascontiguousarray(rgba[...,3])
        self.sdf=torch.empty(alpha.shape,device="cuda")
        distance_images(k,alpha.reshape(-1,size,size),self.sdf.view(-1,size,size))
        _,self.buf=project(k,x,gpu(f[~local],torch.int32),self.cams,size)
        self.x=x[:,self.ids]
        self.ref=self.pressure(self.x,.5)[1]
        self.live=gpu(live[self.ids])
        check=Contact(SimpleNamespace(k=k,faces=gpu(f,torch.int32)))
        self.contact=check
        self.full=x

    def condition(self,v,level):
        a,b=self.edges.cpu().numpy()[:,:2].T
        n=len(self.ids)
        dist=np.linalg.norm(v[self.ids[a]]-v[self.ids[b]],axis=1)
        mat=csr_matrix((1./np.maximum(1.,dist),(a,b)),shape=(n,n))
        op=np.linalg.inv(np.eye(n)+laplacian(mat+mat.T).toarray()*level)
        return gpu(op/op.sum(1,keepdims=True))

    def fill(self,x):
        p=self.full.clone()
        p[:,self.ids]=x
        return p


def solve(goal,roi,init,v,w,field,D,steps,log,reference):
    ids=roi.ids
    x0=roi.x
    D=gpu(D[ids])
    foot=D<15
    a,b=roi.edges[:,:2].long().T
    i,j,m=roi.faces.long().T
    def length(x):return (x[:,a]-x[:,b]).norm(dim=-1)
    def normal(x):return torch.linalg.cross(x[:,j]-x[:,i],x[:,m]-x[:,i])
    n0=normal(x0)
    axis=n0/n0.square().sum(-1,keepdim=True).clamp_min(1.e-10)
    l0=length(x0).clamp_min(.01)
    rest=length(v[ids][None]).clamp_min(.01)
    minlen=torch.minimum(rest*.69,l0*.96)
    maxlen=torch.maximum(rest*1.35,l0*1.05)
    A=field[:,ids]
    u=v[ids]
    start=u+reference[:,ids]
    nl=normal(start)
    ln=length(start)
    nx=nl/nl.square().sum(-1,keepdim=True).clamp_min(1.e-10)
    step=torch.zeros_like(init,requires_grad=True)
    opt=torch.optim.Adam([step],lr=.22,betas=(.85,.985))
    op=roi.condition(v.cpu().numpy(),7.)
    # All 24 controls may move. Bias the outer boundary towards the old pose.
    gate=roi.live[None]*(.15+.85*((83.-D)/13.).clamp(0,1.))
    goal=goal[:,ids][:,foot]
    floor=goal[:,:,2].amin(1)
    priority=torch.ones_like(roi.ref,dtype=torch.float32)
    for it in range(steps+1):
        frac=it/steps
        opt.param_groups[0]["lr"]=.137*(1.-frac)**1.44+.0012
        opt.zero_grad()
        lag=(op@step)*gate[...,None]
        q=init+lag
        x=evaluate(A,u,w,q)
        grad,err=roi.pressure(x,.45+3.*frac,priority)
        gain=roi.ref-err
        priority=.73*priority+.27*(1.+(-gain.float()*.28).clamp(0,8.))
        if it%10==0 or it==steps:
            roi.contact.refresh(roi.fill(x.detach()))
        length1=length(x)
        ratio=length1/l0
        area=(normal(x)*axis).sum(2)
        disp=x-x0
        bend=disp.roll(-1,0)+disp.roll(1,0)-2.*disp
        gap=x[:,foot]-goal
        under=x[:,foot,2].amin(1)-floor
        gross=(minlen-length1).relu().square()+(length1-maxlen).relu().square()
        excess=torch.relu(abs(ratio-1.)-.38)
        loss=(1.+3.*frac**2)*(grad.detach()*x).sum()+.009*gap.square().sum()+7.*under.square().sum()
        loss=loss+.041*bend.square().sum()+.0025*lag.square().sum()
        loss=loss+.12*abs(length1-l0).square().sum()+(2.5+frac*10.)*gross.sum()
        loss=loss+(9.+frac**2*32.)*excess.square().sum()+(12.+frac**2*31.)*torch.relu(.51-area).square().sum()
        # Check both the posed mesh and the controls that store its pre-skin deformation.
        area_local=(normal(u+q)*nx).sum(-1)
        ratio_local=length(u+q)/ln
        loss=loss+(2.+frac**2*58.)*(torch.relu(.425-area_local).square().sum()+torch.relu(abs(ratio_local-1.)-.385).square().sum())
        if roi.contact.entries is not None and len(roi.contact.entries[0]):
            loss=loss+91.*roi.contact.loss(roi.fill(x))
        if it%100==0 or it==steps:
            log("shape",it,"gain",int(gain.sum()),"worse",int((gain<0).sum()),int(gain.min()),
                "contacts",roi.contact.total,"area",round(float(area.detach().min()),3),
                "pre",round(float(area_local.detach().min()),3),"reach",round(float(under.abs().detach().max()),2))
        if it==steps:break
        loss.backward()
        opt.step()
    return q.detach()


def setup_patch(k,points,faces,edit,seq):
    x,y=np.int32(np.array(seq.orbit.anchor)+.5)-[108,164]
    cams=np.stack([np.column_stack([seq.orbit.basis(d,30),[*np.subtract(seq.orbit.anchor,[x,y]),0]]) for d in range(32)])
    rgba=np.stack([[np.asarray(seq.frame(d,t))[y:y+216,x:x+216] for d in range(32)] for t in range(seq.period)])
    if rgba.shape!=(45,32,216,216,4):raise ValueError("Check crop")
    return Region(k,points,faces,edit,rgba,cams)


def measure(v,f,source,pose,initial,shapes):
    tri=gpu(f,torch.long)
    edges=gpu(edge_faces(f)[:,:2],torch.long)
    def report(x,y):
        a,b=triangle_ratios(x,y,tri,edges)
        return dict(area=float(a.min()),short=float(b.min()),long=float(b.max()))
    return dict(posed=report(source,pose),local=report(v+initial,v+shapes))


def fit(src,ref,dest,seq,steps):
    begin=time.monotonic()
    def log(*a):print(seq.unit.name,round(time.monotonic()-begin,1),*a,flush=True)
    record=read(src/"result.json")
    for folder in (src,ref):
        info=read(folder/"result.json")
        if info["name"]!=folder.name or any(sha(folder/f)!=h for f,h in info["files"].items()):
            raise ValueError("Stale source")
    mesh=load_surface(output_folder(record["rig"],src.name),seq.orbit.meters_per_pixel)
    with np.load(src/"correction.npz") as data:pack=dict(data)
    v=pack["base"]
    f=mesh.faces
    w=pack["weights"]
    base=pack["points"]
    if (not np.allclose(mesh.vertices,v,atol=.00002,rtol=0) or not np.allclose(w,schedule(45,24))
            or seq.period!=45 or src.name!="chariot_archer" or ref.name!="chariot"):
        raise ValueError("Unsupported stride")
    sk=Skin.load(src/"skin.npz")
    donor=Skin.load(ref/"skin.npz")
    chain=chain_ids(sk)
    leg=Leg(sk,v,f,pack,chain,base)
    D=reach(v,f)
    edit=leg.sel|(D<81.)
    if np.any(np.load(src/"standing.npz")["roles"][edit]!="Horse") or not leg.sel[np.argmin(D)]:
        raise ValueError("Check hoof surface")
    dest.mkdir(parents=True,exist_ok=False)
    k=Kernels()
    pos,weights,old=map(gpu,(v,w,pack["shape"]))
    x=evaluate(affine(sk,1),pos,weights,old)
    if np.max(abs(x.cpu().numpy()-base))>.001:raise ValueError("Reference motion")
    mix=window()
    seed=guide(sk,donor,mix*.99)
    target=evaluate(affine(seed,1),pos,weights,old)
    goal=desired(sk,seed,base,target,D)
    skin=mate(leg,sk,goal,mix,480,log)
    field=affine(skin,1)
    raw=evaluate(field,pos,weights,old)
    delta=torch.linalg.solve(field[:,edit,:,:3],(goal-raw)[:,edit][...,None])[...,0]
    new=old.clone()
    new[:,edit]+=corrections(gpu(np.linalg.pinv(w)),delta)
    new[:10]=old[:10]
    roi=setup_patch(k,x,f,edit,seq)
    new[:,roi.ids]=solve(target,roi,new[:,roi.ids],pos,weights,field,D,steps,log,old)
    p=evaluate(field,pos,weights,new)
    gain=roi.ref-roi.pressure(p[:,roi.ids],1.)[1]
    stats=measure(pos,f,x,p,old,new)
    if (not torch.isfinite(new).all() or int(gain.sum())<50000 or stats["posed"]["area"]<.35
            or stats["local"]["area"]<.25 or not torch.equal(old[:,~edit],new[:,~edit])
            or float((x[:,~edit]-p[:,~edit]).abs().max())>.0001):
        raise ValueError("Candidate failed integrity checks")
    foot=D<15
    low=lambda z:z[:,foot,2].amin(1).cpu().numpy()
    sole=np.stack([low(z) for z in (x,target,p)],axis=1)
    if abs(sole[:,1]-sole[:,2]).max()>1.:raise ValueError("Unexpected height of hoof")
    skin.save(dest/"skin.npz")
    np.savez(dest/"correction.npz",**dict(pack,points=p.cpu().numpy(),shape=new.cpu().numpy()))
    np.savez(dest/"patch.npz",edit=edit,sole=sole,errors=gain.cpu().numpy(),distance=D)
    stats.update(gain=int(gain.sum()),worse=int((gain<0).sum()),amplitude=float(new.norm(dim=2).max()))
    save(dest/"fit.json",dict(stats=stats,rig=record["rig"],source=sha(src/"result.json"),
        guide=dict(name=ref.name,model=sha(ref/"result.json")),walk=sha(seq.unit.sheet),
        files={p.name:sha(p) for p in dest.glob("*.npz")}))
    log("solved",stats)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("parent","output"):parser.add_argument(key)
    parser.add_argument("--steps",type=int,default=850)
    args=parser.parse_args()
    light()
    unit=discover(ASSETS)["chariot_archer"]
    fit(output_folder(args.parent,unit.name),output_folder(args.parent,"chariot"),
        output_folder(args.output,unit.name),PixelCentre(unit),args.steps)