"""Reconstruct the trireme as a fixed-topology ship, sail and 30 articulated oars."""
import argparse
import json
import os
import time

import numpy as np
import torch

from night_worker import save,sha,throttle
from refine_dense import inspect
from refine_export import export
from refine_fit import Skin
from refine_hull_cut import trim
from refine_oars import observe,motion,assemble
from refine_oar_seats import seating
from refine_polish import load_surface,validate_parent
from refine_row_fit import solve
from refine_shape import prepare
from refine_source import output_folder
from refine_suite import verified


def build(version,parent,steps,radius,slope):
    start=time.monotonic()
    name="trireme"

    def tick(v):
        print(name,round(time.monotonic()-start,1),v,flush=True)

    src=output_folder(parent,name)
    dest=output_folder(version,name)
    if src==dest or (dest/"report.json").is_file():raise FileExistsError(dest)
    if not verified(src) or steps<1:raise ValueError("Check the parent clip and iteration count")
    unit,seq,lib,_,_,angle,_,prev=prepare(name,tick,True)
    rec=json.loads((src/"report.json").read_bytes())
    if (json.loads(json.dumps(seq.manifest()))!=rec["registration"] or rec["angle"]!=angle or
            rec["previous_hash"]!=sha(prev/"walk.glb")):
        raise ValueError("The reference changed")
    bind=rec["bind"]
    scale=seq.orbit.meters_per_pixel
    m=load_surface(src,scale)
    prior=Skin.load(src/"skin.npz")
    validate_parent(src,m,prior,scale)
    dest.mkdir(exist_ok=True,parents=True)
    tick("Reading both banks from the synchronized masks")
    track=observe(seq,lib,angle)
    body,_,wall=trim(m,prior,radius,slope)
    tick(("hull",len(body.vertices),"cut faces",len(body.faces)-wall))
    hull,poses,sample,history,field=solve(seq,angle,body,motion(m,prior),track,bind,radius,slope,steps,tick)
    torch.cuda.empty_cache()
    ports,gaps=seating(body,hull,field[0],poses,sample)
    ship,rig=assemble(body,hull,bind,poses,sample,field,ports)
    if not np.allclose(rig.points(ship.vertices)[bind],ship.vertices,atol=.0002,rtol=0.):
        raise ValueError("Inconsistent bind pose")
    info=dict(meters_per_pixel=scale,hull_vertices=len(body.vertices),hull_faces=len(body.faces),
              long_per_side=8,short_per_side=7,period=seq.period,gap_prediction_px=float(gaps.max()),
              substeps=16,fit_views=32,visible_span_px=[float(poses[2].min()),float(poses[2].max())])
    tick(info)
    save(dest/"oars.json",info)
    save(dest/"parent.json",dict(version=parent,hash=rec["hashes"]["walk.glb"],
                                 steps=steps,radius=radius,slope=slope))
    save(dest/"history.json",history)
    np.savez(dest/"rowing.npz",hull=hull,origin=poses[0],frame=poses[1],length=poses[2],dry=poses[3],
             track=track,sample=sample,ports=ports,shift=field[0],wind=field[1])
    np.savez(dest/"surface.npz",v=ship.vertices,f=ship.faces)
    rig.save(dest/"skin.npz")
    torch.cuda.empty_cache()
    export(unit,seq,lib,angle,bind,ship,rig,prev,dest,tick,all_phases=True)
    validate_parent(dest,ship,rig,scale)
    tick("Measuring the reloaded oars between keyframes")
    inspect(version+"/"+name,unit,16)


if __name__=="__main__":
    device=os.environ.get("CUDA_VISIBLE_DEVICES")
    throttle(2)
    if device is None:os.environ.pop("CUDA_VISIBLE_DEVICES",None)
    else:os.environ["CUDA_VISIBLE_DEVICES"]=device
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument("--version",required=True)
    parser.add_argument("--parent",default="polish_v30")
    parser.add_argument("--steps",type=int,default=420)
    parser.add_argument("--radius",type=float,default=64.)
    parser.add_argument("--slope",type=float,default=.69)
    args=parser.parse_args()
    build(args.version,args.parent,args.steps,args.radius,args.slope)