"""Correct tiny subframe contacts without changing the UV layout or joint tracks."""
import argparse
import json
import os
import shutil
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

from night_hull import native
from night_worker import save,sha,throttle
from refine_color import refine,replace_atlas,samples
from refine_contact import Contact
from refine_contours import Silhouettes,edge_faces,gpu
from refine_dense import inspect
from refine_export import assess
from refine_fit import Skin
from refine_polish import load_surface,validate_parent
from refine_shape import previous
from refine_source import PixelCentre,ASSETS,ROOT,discover,output_folder
from refine_subframe import affine
from refine_suite import verified,require_plain_surface
from rig_gltf import TO_GLTF,read_glb,save_glb,accessor


def write_rest(source,target,scale,before,after):
    """Update the welded positions, including all split vertices, in the same rig."""
    if not np.array_equal(before.faces,after.faces):raise ValueError("Topology changed")
    tree,original=read_glb(source)
    raw=bytearray(original)
    mesh,=tree["meshes"]
    part,=mesh["primitives"]
    attr=part["attributes"]
    if "TANGENT" in attr or "targets" in part:raise ValueError("Unsupported dependent vertex data")
    pos=accessor(tree,raw,attr["POSITION"])
    normal=accessor(tree,raw,attr["NORMAL"])
    dist,ids=cKDTree(before.vertices).query(pos@TO_GLTF/scale)
    if dist.max()>.0004 or len(np.unique(ids))!=len(before.vertices):
        raise ValueError("Cannot map original UV seams")
    pos[:]=after.vertices[ids]@TO_GLTF.T*scale
    normal[:]=after.vertex_normals[ids]@TO_GLTF.T
    for name,array in (("POSITION",pos),("NORMAL",normal)):
        spec=tree["accessors"][attr[name]]
        if "min" in spec:spec["min"]=array.min(0).tolist()
        if "max" in spec:spec["max"]=array.max(0).tolist()
    save_glb(tree,raw,target)


def surface(seq,angle,mesh,skin,steps,tick):
    model=Silhouettes(seq,angle,mesh)
    base=gpu(mesh.vertices)
    field=affine(skin,16)
    field=torch.cat((field,torch.eye(3,4,device=base.device).expand(1,len(base),3,4)))
    contacts=Contact(model)
    locked=np.array([name.startswith(("Basket","Wheel.","Detail.")) for name in skin.names])
    fixed=gpu((locked[skin.ids]*skin.weights).sum(1)>.55,torch.bool)
    a,b=gpu(edge_faces(mesh.faces)[:,:2],torch.long).T
    i,j,k=model.faces.T
    n=torch.linalg.cross(base[j]-base[i],base[k]-base[i])
    area=n.norm(dim=-1).clamp_min(.0001)
    normal=n/area[:,None]
    x=torch.zeros_like(base,requires_grad=True)
    opt=torch.optim.Adam([x],lr=.006)
    history=[]
    best=None
    reference=None
    for it in range(steps+1):
        frac=it/steps
        delta=x.masked_fill(fixed[:,None],0.)
        v=base+delta
        poses=(field[:,:,:,:3]@v[None,:,:,None])[...,0]+field[:,:,:,3]
        keys=poses[:-1:16].contiguous()
        grad,scores=model.forces(keys.detach(),limit=1.2,fine=2.3+.7*frac,per_view=True)
        if reference is None:reference=scores
        # Reinforce weak views. Sides are compared over the lower body as well.
        for view in {0,16,int(reference.amin(0).argmin().item())}:
            more,_=model.forces(keys.detach(),limit=1.2,fine=2.1,indices=[view])
            gain=(1.+(.968-scores[:,view]).clamp(0,.1)*45.)/32
            grad+=more*gain[:,None,None]
        if it%6==0 or it==steps:
            pairs=contacts.refresh(poses.detach().contiguous())
            row=[it,float(scores.mean()),float(scores.min()),contacts.total,contacts.peak]
            history.append(row)
            if it%30==0 or it==steps:tick(row)
            quality=(contacts.total,contacts.peak,-row[1]-.08*row[2])
            if best is None or quality<best[0]:best=quality,v.detach().clone()
        if it==steps:break
        signed=(torch.linalg.cross(v[j]-v[i],v[k]-v[i])*normal).sum(-1)
        barrier=((area*.78-signed).relu().square()/area.clamp_min(.05)).sum()
        energy=len(keys)*(.002*delta.square().sum()+.012*(delta[a]-delta[b]).square().sum()+3.*barrier)
        energy=energy+8.*contacts.loss(poses)
        opt.zero_grad(set_to_none=True)
        torch.autograd.backward((keys,energy),(grad,torch.ones_like(energy)))
        opt.param_groups[0]["lr"]=.005*(1-.91*frac)
        opt.step()
        with torch.no_grad():
            x.mul_((.22/x.norm(dim=1,keepdim=True).clamp_min(.001)).clamp_max(1.))
    out=mesh.copy()
    out.vertices=np.asarray(mesh.vertices)+(best[1]-base).cpu().numpy()
    if not out.is_volume or (out.face_normals*mesh.face_normals).sum(1).min()<.15:
        raise ValueError("Unsafe rest distortion")
    return out,history


def trial(unit,version,parent,steps,queue=False,isolated=False,debris=False,leaf=False):
    start=time.monotonic()
    name=unit.name
    def tick(v):print(name,round(time.monotonic()-start,1),v,flush=True)
    src=output_folder(parent,name)
    dest=output_folder(version,name)
    if src==dest or (dest.exists() and not queue) or (dest/"report.json").is_file():raise FileExistsError(dest)
    if sum((isolated,debris,leaf))>1:raise ValueError("Use only one contact mode")
    if not verified(src) or (not (isolated or debris or leaf) and steps<=0):raise ValueError("Invalid input or iteration count")
    require_plain_surface(src)
    report=json.loads((src/"report.json").read_bytes())
    seq=PixelCentre(unit)
    angle=report["angle"]
    prev,_=previous(unit)
    if json.loads(json.dumps(seq.manifest()))!=report["registration"] or sha(prev/"walk.glb")!=report["previous_hash"]:
        raise ValueError("References changed")
    scale=seq.orbit.meters_per_pixel
    original=load_surface(src,scale)
    skin=Skin.load(src/"skin.npz")
    validate_parent(src,original,skin,scale)
    if leaf:
        if queue or (src/"basket.json").is_file():raise ValueError("Requires an independent plain surface")
        from refine_rebind import retime,save_track
        skin,binding=retime(seq,angle,original,skin,tick)
        updated=original
        history=[]
        steps=0
    elif debris:
        if queue or (src/"basket.json").is_file():raise ValueError("Requires an independent plain surface")
        from refine_islands import prune_crossings
        from refine_subdivide import write_split
        updated,skin,fragments=prune_crossings(seq,angle,original,skin,dense=True)
        if not any(item["removed"] for item in fragments):raise ValueError("No unsupported detached pieces")
        tick(("shells",fragments))
        history=[]
        steps=0
    elif isolated:
        if queue or (src/"basket.json").is_file():raise ValueError("Requires an independent plain surface")
        from refine_isolated import separate
        updated,info=separate(original,skin,tick)
        history=[]
        steps=0
    else:
        updated,history=surface(seq,angle,original,skin,steps,tick)
        torch.cuda.empty_cache()
        from refine_subframe import repair
        updated,contacts=repair(updated,skin,tick,iterations=145,include_rest=True,substeps=16)
    torch.cuda.empty_cache()
    dest.mkdir(parents=True,exist_ok=queue)
    for meta in ("basket.json","islands.json"):
        if (src/meta).is_file():shutil.copyfile(src/meta,dest/meta)
    save(dest/"parent.json",dict(version=parent,hash=report["hashes"]["walk.glb"],steps=steps))
    save(dest/"history.json",history)
    if leaf:save(dest/"binding.json",binding)
    elif debris:save(dest/"islands.json",fragments)
    elif isolated:save(dest/"isolated.json",info)
    else:save(dest/"contacts.json",contacts)
    np.savez(dest/"surface.npz",v=updated.vertices,f=updated.faces)
    skin.save(dest/"skin.npz")
    base=dest/"unpainted.glb"
    if leaf:save_track(src/"walk.glb",base,scale,skin,binding)
    elif debris:write_split(src/"walk.glb",base,scale,updated,skin,None)
    else:write_rest(src/"walk.glb",base,scale,original,updated)
    tick("Retaining UVs and refining the shared texture")
    rays,raw=samples(seq,angle,base,rows=seq.period,cap=12_000_000)
    tex=refine(raw,rays,passes=18,diffusion=.08,anchor=.08)
    replace_atlas(base,dest/"walk.glb",tex)
    del rays
    torch.cuda.empty_cache()
    validate_parent(dest,updated,skin,scale)
    assess(unit,seq,native(ROOT),angle,report["bind"],skin,prev,dest,tick,4,True)
    if not queue:inspect(version+"/"+unit.name,unit,16)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--version",required=True)
    parser.add_argument("--steps",type=int,default=120)
    parser.add_argument("--leaf",action="store_true",help="Correct the local translation of a small rigid fragment near contact times")
    parser.add_argument("--dense-debris",action="store_true",help="Reassess detached pieces between keys with source visibility checks")
    parser.add_argument("--isolated",action="store_true",help="Resolve one remaining triangle pair at 16 samples per key")
    parser.add_argument("--queue",action="store_true",help=argparse.SUPPRESS)
    parser.add_argument("cases",nargs="+",help="version/name")
    args=parser.parse_args()
    device=os.environ.get("CUDA_VISIBLE_DEVICES")
    throttle(2)
    if device is None:os.environ.pop("CUDA_VISIBLE_DEVICES",None)
    else:os.environ["CUDA_VISIBLE_DEVICES"]=device
    torch.set_num_threads(1)
    units=discover(ASSETS)
    for case in args.cases:
        parent,key=case.split("/")
        trial(units[key],args.version,parent,args.steps,args.queue,args.isolated,args.dense_debris,args.leaf)