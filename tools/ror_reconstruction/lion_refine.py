"""Regularise the lion's local skin deformation over the whole cycle and restore paw clearance."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F
from audit_export import normalize
from lion_fit import tensor, transforms, exp_rotation
from lion_skin import BIND, COUNT
from orbit import Orbit
from reconstruct_cycle import sha256, write_json
from rig_gltf import write_rig


def refine(cycle,cache,source,out,iterations):
    model=cache/"model.glb"
    fit=json.loads((source/"fit.json").read_bytes())
    meta=json.loads((cache/"bake.json").read_bytes())
    cfg=Orbit(**json.loads((cycle/"cycle-input.json").read_bytes())["preset"])
    if fit["source_sha256"]!=sha256(model) or fit["model_sha256"]!=sha256(source/"lion-rig.glb"):
        raise ValueError("Check the baked model and fitted rig")
    if meta["cycle"]!=sha256(cycle/"aligned/cycle.json"):
        raise ValueError("Stale cycle")
    scale=cfg.meters_per_pixel
    z=np.load(source/"fit.npz")
    v,f,inv,ids,wt,parents=(z[k] for k in ("rest","f","inv","ids","w","parents"))
    ref=tensor(z["init"][BIND])
    goal=tensor(z["pos"])
    rot0=tensor(z["world"])
    path0=tensor(z["path"])
    active,ix=np.unique(f,return_inverse=True)
    # Triangle Jacobians in an orthonormal tangent frame, independent of edge length.
    a,b,c=v[f].astype(float).transpose(1,0,2)
    d=np.stack([b-a,c-a],axis=-1)
    Q,R=np.linalg.qr(d)
    normal=tensor(np.cross(Q[:,:,0],Q[:,:,1]))
    q=tensor(Q)
    invR=tensor(np.linalg.inv(R))
    index=torch.tensor(ix.reshape(-1,3),device="cuda",dtype=torch.long)
    rests=tensor(np.column_stack([v[active],np.ones(len(active))]))
    group=torch.tensor(ids[active].astype(int),device="cuda",dtype=torch.long)
    base=tensor(wt[active])
    n=len(fit["bones"])
    campos=torch.tensor(active,device="cuda")
    reference=goal[:,campos]
    delta=torch.nn.Parameter(torch.zeros_like(base))
    move=torch.nn.Parameter(torch.zeros_like(path0))
    turn=torch.nn.Parameter(torch.zeros_like(path0))
    mask=torch.ones((COUNT,n,1),device="cuda")
    mask[BIND]=0
    mask[:,20:]=0
    mask[:,:4]*=.2
    op=torch.optim.Adam([dict(params=[delta],lr=.007),dict(params=[move],lr=.28),dict(params=[turn],lr=.012)])
    fields=tensor(np.load(cache/"sdf.npy").astype(np.float32))[:,None]
    origin=tensor(cfg.volume_min)
    extent=(tensor(fields.shape[2:])-1)*meta["step"]
    def rho(x):
        return torch.sqrt(x.square()+1)-1
    def diff(x):
        return x.roll(1,0)+x.roll(-1,0)-2*x
    def length(x):
        return torch.sum(x.square(),dim=-1)
    anchors=[]
    for j in (7,11,15,19):
        sel=np.where((v[active,2]<13)&(abs(ids[active,0]-j)<=1))[0]
        anchors.append(sel)
    heights=torch.stack([reference[:,inds,2].amin(1) for inds in anchors],1)
    # Forepaws pass just inside the hind paws. Keep facing patches apart
    # only where they overlap in the perpendicular projection.
    x,y,z0=v[active].T
    dominant=ids[active,0]
    gaps=[]
    def avoid(first,second,frames,axis):
        a,b=[torch.tensor(np.where(t)[0],device="cuda") for t in (first,second)]
        dirs=tensor(axis)
        gaps.append((a,b,frames,dirs))
    for j,sgn,k in ((4,-1,13),(12,1,28)):
        fore=(dominant>=j)&(dominant<j+4)&(z0<18)
        hind=(dominant>=j+4)&(dominant<j+8)&(z0<19)
        avoid(fore,hind,[(k+i)%COUNT for i in range(-2,3)],[sgn,0,0])
    arm=(x<0)&(x>-15)&(y<-27)&(y>-44)&(z0<30)&(z0>19)
    chest=(x>-10)&(x<5)&(y>-18)&(y<0)&(z0>30)&(z0<42)
    avoid(arm,chest,[10,11,12,13,14,15],[0,0,1])
    def clearance(p):
        error=0.
        for a,b,frames,axis in gaps:
            pts=p[frames]
            h=pts[:,b,None,:]-pts[:,None,a,:]
            dz=(h*axis).sum(-1)
            side=length(h)-dz.square()
            gap=dz+.165*side
            error=error+torch.relu(1.05-gap.amin((1,2))).square().mean()
        return error
    # Keep the distal volumes even when the paw rolls over the wrist. The
    # surface distance alone can explain a missing paw by the nearby shin.
    points=[]
    gen=np.random.default_rng(42)
    for t in range(COUNT):
        o=np.load(cycle/f"aligned/{t:02}.npz")["v"]
        o=o[(o[:,2]<32)&(o[:,1]<94)]
        points.append(o[gen.integers(len(o),size=3200)])
    points=np.array(points)
    paw_targets=tensor(points)
    frames=torch.arange(COUNT,device="cuda")[:,None]
    last=np.nonzero((z0<40)&(y<94))[0]
    lower=torch.tensor(last,device="cuda")
    paw_tri=tensor((v[f].mean(1)[:,2]<21)&(v[f].mean(1)[:,1]<95))

    # Four influences per vertex. A projected step keeps unused weights available.
    for step in range(iterations+1):
        if step in [iterations//2,iterations*4//5,iterations*19//20]:
            for params in op.param_groups:
                params["lr"]*=.38
        w=base+delta
        w=w/w.sum(1,keepdim=True)
        dense=torch.zeros((len(active),n),device="cuda").scatter(1,group,w)
        rot=exp_rotation(turn*mask)@rot0
        path=path0+move*mask
        tx=transforms(rot,path,ref)
        features=(dense[:,:,None]*rests[:,None]).reshape(len(active),-1)
        p=features@tx
        A=p[:,index[:,0]]
        B=p[:,index[:,1]]-A
        C=p[:,index[:,2]]-A
        u=B*invR[None,:,0,0,None]
        t=B*invR[None,:,0,1,None]+C*invR[None,:,1,1,None]
        area=torch.cross(u,t,dim=2)
        with torch.no_grad():
            m=dense[index].mean(1)@rot.reshape(COUNT,n,9)
            tri_rotation=m.reshape(COUNT,-1,3,3)
            nn=F.normalize((tri_rotation@normal[...,None]).squeeze(-1),dim=2)
            axes=tri_rotation@q
        signed=(area*nn).sum(-1)
        jac=(length(u-axes[:,:,:,0])+length(t-axes[:,:,:,1])).mean()
        stretch=((length(u)-1).square()+(length(t)-1).square()+2*(u*t).sum(-1).square()).mean()
        neg=torch.relu(.31-signed)
        flip=neg.square().mean()+.035*neg.square().amax(0).mean()
        grid=((p-origin)/extent*2-1).flip((-1,)).reshape(COUNT,1,1,-1,3)
        field=F.grid_sample(fields,grid,padding_mode="border",align_corners=True).reshape(COUNT,-1)
        sdf=(rho(field)*(1+.4*(field<0))).mean()
        dev=rho(p-reference).mean()
        soles=torch.stack([p[:,inds,2].amin(1) for inds in anchors],1)
        contact=rho(soles-heights).mean()
        regular=turn.square().mean()*2+move.square().mean()*.003+diff(move).square().mean()*.016
        loss=(sdf+.22*dev+.60*contact+regular+1.65*jac+1.35*stretch+flip*85
              +.19*rho(diff(p)).mean()+.25*delta.square().mean())
        if step%22==0:
            src=p[:,lower].detach().cpu().numpy()
            nearest=np.stack([last[cKDTree(a).query(b)[1]] for a,b in zip(src,points)])
            chosen=torch.tensor(nearest,device="cuda")
        coverage=rho(p[frames,chosen]-paw_targets).mean()
        rigidity=(torch.relu(.85-signed).square()*paw_tri[None]).mean()
        gaploss=clearance(p)
        loss=loss+.065*gaploss+1.65*coverage+7.*rigidity
        if step%50==0 or step==iterations:
            print(step,*[round(x.item(),5) for x in (loss,sdf,dev,jac,stretch,flip,contact,signed.min(),gaploss,coverage)],
                  int((signed<0).sum()),flush=True)
        if step<iterations:
            op.zero_grad(set_to_none=True)
            loss.backward()
            op.step()
            with torch.no_grad():
                w=(base+delta).clamp(min=0.)
                delta.copy_(w/w.sum(1,keepdim=True)-base)
                for param in (turn,move):
                    param.mul_(mask!=0)
    out.mkdir(exist_ok=True,parents=True)
    wt[active]=w.detach().cpu().numpy()
    wt[wt<1e-5]=0
    wt/=wt.sum(1,keepdims=True)
    world=rot.detach().cpu().numpy().astype(float)
    path=path.detach().cpu().numpy().astype(float)
    parent_inv=world[:,parents[1:]].transpose(0,1,3,2)
    relative=path.copy()
    relative[:,1:]=(parent_inv@(path[:,1:]-path[:,parents[1:]])[...,None])[...,0]
    local=world.copy()
    local[:,1:]=parent_inv@world[:,1:]
    dest=out/"lion-rig.glb"
    with TemporaryDirectory(dir=out) as tmp:
        stage=Path(tmp)/"skin.glb"
        write_rig(model,stage,fit["bones"],parents.tolist(),z["init"][BIND]*scale,z["ends"][BIND]*scale,
                  ids[inv],wt[inv],local,path[:,0]*scale,fit["frame_ms"],label="Lion",translations=relative*scale)
        normalize(stage,dest)
    pos=np.array([((np.einsum("vkij,vkj->vki",r[ids],v[:,None]-z["init"][BIND][ids])+j[ids])
                   *wt[:,:,None]).sum(1) for r,j in zip(world,path)])
    np.savez(out/"fit.npz",world=world,path=path,pos=pos,rest=v,ids=ids,w=wt,f=f,init=z["init"],
             ends=z["ends"],inv=inv,parents=parents)
    fit.update(model_sha256=sha256(dest),refine_steps=iterations)
    write_json(out/"fit.json",fit)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cycle",type=Path)
    cli.add_argument("cache",type=Path)
    cli.add_argument("source",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--steps",type=int,default=480)
    args=cli.parse_args()
    refine(args.cycle,args.cache,args.source,args.out,args.steps)
