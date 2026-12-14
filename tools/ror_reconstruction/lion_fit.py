"""Fit one smooth, textured feline rig to the registered game cycle on CUDA."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F
import trimesh

from audit_export import normalize
from lion_skin import BIND, COUNT, influences, landmarks, initial_rotation
from orbit import Orbit
from reconstruct_cycle import sha256, write_json
from rig_fit import exp_rotation, transforms
from rig_gltf import read_mesh, write_rig


def tensor(x):
    return torch.tensor(np.asarray(x),dtype=torch.float32,device="cuda")


def fit(cycle,cache,out,iterations):
    model=cache/"model.glb"
    meta=json.loads((cache/"bake.json").read_bytes())
    if meta["cycle"]!=sha256(cycle/"aligned/cycle.json") or meta["model"]!=sha256(model):
        raise ValueError("Stale bake")
    info=json.loads((cycle/"cycle-input.json").read_bytes())
    cfg=Orbit(**info["preset"])
    assert meta["bind"]==BIND and cfg.frames_per_direction==COUNT
    scale=cfg.meters_per_pixel
    hulls=[np.load(cycle/f"aligned/{i:02}.npz")["v"] for i in range(COUNT)]
    names,parents,starts,ends=landmarks(hulls)
    initial=initial_rotation(starts,ends)
    raw,_,tri,_,_=read_mesh(model)
    v,inv=np.unique(raw/scale,axis=0,return_inverse=True)
    f=inv[tri]
    mesh=trimesh.Trimesh(v,f,process=False)
    assert mesh.is_volume and mesh.euler_number==2
    ids,wt,paws=influences(v,f,starts[BIND],ends[BIND])
    print("Sole samples",list(map(len,paws)),flush=True)
    weights=np.zeros((len(v),len(names)))
    np.put_along_axis(weights,ids,wt,axis=1)
    feats=tensor((weights[:,:,None]*np.column_stack([v,np.ones(len(v))])[:,None]).reshape(len(v),-1))
    fields=tensor(np.load(cache/"sdf.npy").astype(np.float32))[:,None]
    lo=tensor(cfg.volume_min)
    extent=(tensor(fields.shape[2:])-1)*meta["step"]
    src=tensor(starts)
    goal_tips=tensor(ends)
    init=tensor(initial)
    ref=src[BIND]
    vector=tensor(ends[BIND])-ref
    mask=torch.ones((COUNT,1,1),device="cuda")
    mask[BIND]=0
    rot=torch.nn.Parameter(torch.zeros_like(src))
    loc=torch.nn.Parameter(torch.zeros_like(src))
    optim=torch.optim.Adam([dict(params=[rot],lr=.024),dict(params=[loc],lr=.49)])
    # Keep neighbouring joint endpoints coherent but allow small shoulder
    # translations, scapula sliding and changes in apparent bone lengths.
    children=[j for j in range(1,len(names)) if j not in (4,8,12,16,20)]
    parent=[parents[j] for j in children]
    edge=torch.tensor(mesh.edges_unique.copy(),device="cuda",dtype=torch.long)
    length=tensor(mesh.edges_unique_length).clamp(min=.7)
    region=tensor(np.where(v[:,2]<35,1.9,np.where(v[:,1]>54,1.2,1.)))
    samples=np.random.default_rng(411)
    cloud=np.stack([a[samples.integers(len(a),size=4800)] for a in hulls])
    targets=tensor(cloud)
    order=torch.arange(COUNT,device="cuda")[:,None]
    support=tensor(np.stack([np.roll(np.array([1. if i in phases else 0. for i in range(COUNT)]),lag)
                            for lag in (0,15) for phases in (list(range(0,14))+list(range(24,30)),
                                                            list(range(0,4))+list(range(15,30)))],1))
    def diff(a):
        return a.roll(1,0)+a.roll(-1,0)-2*a
    def rho(a,delta=2.):
        return (a.square()+delta**2).sqrt()-delta
    def outside(pos):
        grid=((pos-lo)/extent*2-1).flip((-1,)).reshape(COUNT,1,1,-1,3)
        return F.grid_sample(fields,grid,padding_mode="border",align_corners=True).reshape(COUNT,-1)
    reverse=None
    for step in range(iterations+1):
        if step in (iterations//2,iterations*4//5):
            for group in optim.param_groups:
                group["lr"]*=.38
        angles=rot*mask
        delta=loc*mask
        rotation=exp_rotation(angles)@init
        joints=src+delta
        tips=joints+(rotation@vector[...,None]).squeeze(-1)
        transform=transforms(rotation,joints,ref)
        pos=feats@transform
        sdf=outside(pos)
        surface=(rho(sdf,1.3)*region*(1+.6*(sdf<0))).mean()
        if step%24==0:
            reverse=torch.tensor(np.stack([cKDTree(p).query(q)[1] for p,q in zip(
                pos.detach().cpu().numpy(),cloud)]),device="cuda")
        coverage=rho(pos[order,reverse]-targets,1.6).mean()
        chain=rho(joints[:,children]-tips[:,parent]).mean()
        length_now=torch.linalg.vector_norm(pos[:,edge[:,0]]-pos[:,edge[:,1]],dim=2)
        strain=((length_now/length-1)**2).mean()
        accel=rho(diff(pos)).mean()
        low=torch.stack([pos[:,indices,2].amin(1) for indices in paws],dim=1)
        contact=(rho(low+1,.65)*support+rho((low+1).clamp(max=0),.48)).mean()
        prior=rho(delta).mean()+.45*rho(tips-goal_tips).mean()
        loss=(surface+1.4*coverage+.41*chain+.059*prior+.31*accel+.48*contact
              +4*angles.square().mean()+12*strain+.18*diff(rotation).square().mean())
        if step%40==0 or step==iterations:
            print(step,*[round(x.item(),4) for x in (loss,surface,coverage,chain,strain,contact)],flush=True)
        if step<iterations:
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
    out.mkdir(exist_ok=True,parents=True)
    world=rotation.detach().cpu().numpy().astype(float)
    path=joints.detach().cpu().numpy().astype(float)
    parent_inv=world[:,parents[1:]].transpose(0,1,3,2)
    relative=path.copy()
    relative[:,1:]=(parent_inv@(path[:,1:]-path[:,parents[1:]])[...,None])[...,0]
    local=world.copy()
    local[:,1:]=parent_inv@world[:,1:]
    dest=out/"lion-rig.glb"
    with TemporaryDirectory(dir=out) as tmp:
        stage=Path(tmp)/"skin.glb"
        write_rig(model,stage,names,parents,starts[BIND]*scale,ends[BIND]*scale,
                  ids[inv],wt[inv],local,path[:,0]*scale,info["frame_ms"],label="Lion",translations=relative*scale)
        normalize(stage,dest)
    np.savez(out/"fit.npz",world=world,path=path,pos=pos.detach().cpu().numpy(),rest=v,
             ids=ids,w=wt,f=f,init=starts,ends=ends,inv=inv,parents=parents)
    write_json(out/"fit.json",dict(model_sha256=sha256(dest),source_sha256=sha256(model),
               bones=names,bind=BIND,frames=COUNT,frame_ms=info["frame_ms"],iterations=iterations,
               elevation=json.loads((cycle/"aligned/cycle.json").read_bytes())["elevation"]))
    print("Exported",dest,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cycle",type=Path)
    cli.add_argument("cache",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--iterations",type=int,default=240)
    args=cli.parse_args()
    fit(args.cycle,args.cache,args.out,args.iterations)
