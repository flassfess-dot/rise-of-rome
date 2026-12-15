"""Continue from the verified carriage variants with rigid, phase-locked wheels."""
import argparse
import json
import os
import time
import numpy as np
import torch
import trimesh

from refine_source import output_folder
from refine_shape import prepare
from refine_fit import Skin
from refine_polish import load_surface,validate_parent
from refine_rolling import calibrate,controls,pieces,remove_fragments,rims
from refine_wheels import AXLES,observations,periodic,verify_rotation
from refine_tune import optimize
from refine_export import export
from refine_fair import finish
from refine_hinges import resolve
from refine_subframe import repair
from refine_contours import gpu
from night_worker import save,sha,throttle


def horse_parts(mesh,skin,name):
    if name!="scythed_chariot":return []
    first=min(int(c.min()) for c in rims(mesh,skin))
    groups=[g for g in pieces(mesh) if len(g)>4000 and mesh.vertices[g,1].mean()<-35.]
    if len(groups)!=2:raise ValueError("Both animals must remain distinct")
    left,right=sorted(groups,key=lambda g:mesh.vertices[g,0].mean())
    if not np.array_equal(np.sort(np.r_[left,right]),np.arange(len(left)+len(right))):
        raise ValueError("Unexpected team ordering")
    a,b=len(left),len(left)+len(right)
    def part(i,j):
        f=mesh.faces
        return trimesh.Trimesh(mesh.vertices[i:j],f[(f[:,0]>=i)&(f[:,0]<j)]-i,process=False)
    return [part(0,a),part(a,b),part(b,first)]


class KeepClear:
    """Keep the original carriage shell and hind hooves out of the swept rims."""
    def __init__(self,m,skin,name,parts):
        self.parts=parts
        self.r=AXLES[name][3]
        self.width=AXLES[name][5]
        wheels=controls(skin)
        self.centers=gpu(skin.joints[wheels])
        moving=np.isin(skin.ids[:,0],wheels)
        ids=np.flatnonzero(~moving & (m.vertices[:,1]>-28)&(m.vertices[:,2]<120))
        self.ids=gpu(ids,torch.long)
        edges=m.edges_unique
        self.edges=gpu(edges[np.isin(edges,ids).all(1)],torch.long)
        if parts:
            self.a=len(parts[0].vertices)
            self.b=self.a+len(parts[1].vertices)

    def __call__(self,xyz):
        a,b=self.edges.T
        pts=torch.cat([xyz[:,self.ids],(xyz[:,a]+xyz[:,b])*.5],1)
        local=pts-self.centers[(pts[:,:,0]>0).long()]
        radius=(local[:,:,1:].square().sum(2)+.0001).sqrt()
        half=torch.where(radius<8.5,10.5,self.width*.5+.9)
        penetration=torch.minimum(half-local[:,:,0].abs(),self.r+1.15-radius).relu()
        loss=8.*penetration.square().sum()
        if self.parts:
            gap=(xyz[:,:self.a,0]+5.25).relu().square().sum()
            gap=gap+(5.25-xyz[:,self.a:self.b,0]).relu().square().sum()
            loss=loss+3.*gap
        return loss


def profile(seq,prev,dest):
    obs=observations(seq)
    new=verify_rotation(seq,dest)
    old=verify_rotation(seq,prev)
    result=dict(source=periodic(obs),initial=periodic(old),refined=periodic(new),
                profile_mae_before=float(abs(obs-old).mean()),profile_mae_after=float(abs(obs-new).mean()))
    save(dest/"wheels.json",result)
    return result


def trial(name,version,parent,steps,rim_steps,folds=True,substeps=4,all_phases=False):
    start=time.monotonic()
    def tick(v):print(name,round(time.monotonic()-start,1),v,flush=True)
    src=output_folder(parent,name)
    dest=output_folder(version,name)
    if src==dest or (dest.exists() and any(p.name!="run.log" for p in dest.iterdir())):
        raise FileExistsError(dest)
    from refine_suite import verified
    if not verified(src):raise ValueError("Input export is incomplete")
    unit,seq,lib,_,_,angle,_,prev=prepare(name,tick,True)
    rec=json.loads((src/"report.json").read_bytes())
    if (json.loads(json.dumps(seq.manifest()))!=rec["registration"] or rec["angle"]!=angle or
        sha(prev/"walk.glb")!=rec["previous_hash"] or sha(src/"walk.glb")!=rec["hashes"]["walk.glb"]):
        raise ValueError("Reference changed")
    bind=rec["bind"]
    mesh=load_surface(src,seq.orbit.meters_per_pixel)
    skin=Skin.load(src/"skin.npz")
    validate_parent(src,mesh,skin,seq.orbit.meters_per_pixel)
    dest.mkdir(parents=True,exist_ok=True)
    metrics=periodic(observations(seq))
    if abs(metrics["turns"]-1)>.05:raise ValueError("Unexpected cycle")
    if not (src/"axle.json").is_file():
        mesh,skin,removed=remove_fragments(mesh,skin,name,seq,angle)
        save(dest/"fragments.json",removed)
    if rim_steps:
        mesh,skin,details=calibrate(seq,angle,mesh,skin,metrics,bind,tick,rim_steps)
        save(dest/"calibration.json",details)
    torch.cuda.empty_cache()
    parts=horse_parts(mesh,skin,name)
    previous=(src/"axle.json").is_file()
    if previous:
        mesh,skin,hinges=resolve(mesh,skin,tick)
        save(dest/"initial-hinges.json",hinges)
    guard=KeepClear(mesh,skin,name,parts)
    if steps:
        mesh,skin,history=optimize(seq,mesh,skin,angle,tick,steps,polish=True,precise=previous,subdivided=previous,clearance=guard,settle=previous and substeps>4)
        save(dest/"history.json",history)
    torch.cuda.empty_cache()
    mesh,contacts=repair(mesh,skin,tick,substeps=substeps,include_rest=substeps>4)
    save(dest/"contacts.json",contacts)
    if folds:
        mesh,skin,detail=finish(mesh,skin,tick)
        save(dest/"fair.json",detail)
    mesh,skin,hinges=resolve(mesh,skin,tick)
    save(dest/"hinges.json",hinges)
    parts=horse_parts(mesh,skin,name)
    np.savez(dest/"surface.npz",v=mesh.vertices,f=mesh.faces)
    skin.save(dest/"skin.npz")
    save(dest/"parent.json",dict(version=parent,hash=rec["hashes"]["walk.glb"],steps=steps,
                                rim_steps=rim_steps,folds=folds,substeps=substeps,all_phases=all_phases))
    save(dest/"axle.json",dict(meters_per_pixel=seq.orbit.meters_per_pixel,spokes=metrics["spokes"],
                                horse_vertices=[len(p.vertices) for p in parts[:2]]))
    torch.cuda.empty_cache()
    export(unit,seq,lib,angle,bind,mesh,skin,prev,dest,tick,all_phases=all_phases)
    if parts:
        from refine_team import validate_separation
        validate_separation(dest,parts,seq.orbit.meters_per_pixel)
    tick(profile(seq,prev,dest))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("names",nargs="+",choices=list(AXLES))
    parser.add_argument("--version",required=True)
    parser.add_argument("--parent",required=True)
    parser.add_argument("--steps",type=int,default=325)
    parser.add_argument("--rim-steps",type=int,default=140)
    parser.add_argument("--all-phases",action="store_true")
    parser.add_argument("--substeps",type=int,choices=(4,8,16),default=4)
    args=parser.parse_args()
    if min(args.rim_steps,args.steps)<0:parser.error("Nonnegative steps required")
    device=os.environ.get("CUDA_VISIBLE_DEVICES")
    throttle(2)
    if device is None:os.environ.pop("CUDA_VISIBLE_DEVICES",None)
    else:os.environ["CUDA_VISIBLE_DEVICES"]=device
    torch.set_num_threads(1)
    for name in args.names:trial(name,args.version,args.parent,args.steps,args.rim_steps,substeps=args.substeps,all_phases=args.all_phases)