"""Restore measured openings in an already registered and checked moving chariot."""
import argparse
import json
import os
import time

import numpy as np
import torch

from night_hull import native
from night_worker import save,sha,throttle
from refine_color import refine,replace_atlas,samples
from refine_contours import Kernels
from refine_correct import schedule
from refine_deform import replay_error
from refine_dense import inspect,result
from refine_export import assess
from refine_fit import Skin
from refine_motion import result as motion_result
from refine_polish import load_surface
from refine_shape import previous
from refine_source import ASSETS,ROOT,PixelCentre,discover,output_folder
from refine_suite import verified


from refine_attachment import audit,frozen_plan
from refine_opening_field import observations,grid_motion,carve
from refine_opening_skin import prepare


ARCHER_REGIONS=[
    dict(seeds=[[6,180,212],[7,185,209],[8,190,204],[9,205,203]],level=.25,blur=1.4,faces=330,edge=.52,width=.18),
    dict(seeds=[[7,245,204],[8,245,208],[9,245,211]],level=.25,blur=1.4,faces=330,edge=.52,width=.18)
]


def open_body(seq,mesh,skin,shape,old,plan,scale,tick,regions):
    k=Kernels()
    cams,hist=observations(seq,mesh,old,k)
    grid=grid_motion(mesh.vertices.view(np.ndarray),old)
    tick(("all projections",int(hist.sum())))
    curves=[carve(mesh,grid,cams,hist,seq.orbit.anchor,settings) for settings in regions]
    return prepare(mesh,skin,shape,curves,plan["locked"],k,scale,tick)


def run(unit,parent,version,regions):
    start=time.monotonic()
    name=unit.name
    def tick(item):print(name,round(time.monotonic()-start,1),item,flush=True)
    src=output_folder(parent,name)
    dest=output_folder(version,name)
    if dest.exists():
        raise FileExistsError(dest)
    if not verified(src):raise ValueError("Check input checksums")
    def read(key):return json.loads((src/(key+".json")).read_bytes())
    rec,geometry,meta=read("report"),read("geometry"),read("corrective")
    root=ROOT/"experiments"
    digest=sha(src/"walk.glb")
    dense=result(root,digest,geometry["crossing_pairs"],geometry["topology"]["rest_crossing_pairs"])
    seq=PixelCentre(unit)
    prev,_=previous(unit)
    angle=rec["angle"]
    scale=seq.orbit.meters_per_pixel
    motion=motion_result(root,digest,seq.period)
    kinds=[k for k,key in (("axle","rolling"),("basket","carried"),("feature","feature")) if geometry.get(key)]
    if (angle!=30 or not dense or dense["substeps"]!=16 or dense["peak"] or dense["rest"]
            or not motion or motion["partial"] or motion["hits"]
            or "surface_patch" in meta or "stride" in meta or geometry.get("rowing")
            or ("retained" in meta and kinds!=["feature"])
            or kinds!=([meta["attachment"]["kind"]] if "attachment" in meta else [])
            or rec["registration"]!=json.loads(json.dumps(seq.manifest()))
            or rec["previous_hash"]!=sha(prev/"walk.glb")):
        raise ValueError("Requires a clean corrected surface with compatible tracks")
    mesh=load_surface(src,scale)
    skin=Skin.load(src/"skin.npz")
    with np.load(src/"correction.npz") as pack:
        sh=pack["shape"]
        weights=pack["weights"]
        old=pack["points"]
        if (not np.array_equal(mesh.vertices,pack["base"]) or float(pack["scale"])!=scale
                or not np.array_equal(weights,schedule(seq.period,len(sh)))
                or replay_error(src/"walk.glb",mesh,scale,old)>.008):
            raise ValueError("Parent animation mismatch")
    if name!="chariot_archer" or kinds!=["axle"] or seq.period!=45 or seq.orbit.canvas_size!=452:
        raise ValueError("This opening profile uses the registered 45-phase cart")
    plan=frozen_plan(seq,src,mesh,skin,sh,old,meta["attachment"],digest)
    if plan["info"]["horse_vertices"]:raise ValueError("Unexpected second horse")
    solved=open_body(seq,mesh,skin,sh,old,plan,scale,tick,regions)
    body,rig,adjusted,points,bounds,index,used,frozen,info=solved
    if not np.array_equal(used[frozen],plan["locked"]):raise ValueError("Different fixed points")
    plan.update(locked=frozen,rigid=np.searchsorted(used,plan["rigid"]))
    dest.mkdir(parents=True)
    save(dest/"openings.json",info)
    save(dest/"bounds.json",bounds)
    np.savez(dest/"openings.npz",index=index,used=used)
    np.savez(dest/"surface.npz",v=body.vertices,f=body.faces)
    rig.save(dest/"skin.npz")
    np.savez(dest/"correction.npz",points=points,base=body.vertices,scale=scale,weights=weights,shape=adjusted)

    from refine_opening_uv import write,fill_walls
    torch.cuda.empty_cache()
    base=dest/"unpainted.glb"
    original=write(src/"walk.glb",base,mesh,body,rig,adjusted,used,index,scale)
    error=replay_error(base,body,scale,points)
    if not error<=.008:raise ValueError("Incorrect animation after export")
    tick(("replayed",error))
    rays,raw=samples(seq,angle,base,rows=seq.period,cap=seq.period*32*seq.orbit.canvas_size**2)
    settings=dict(passes=100,diffusion=.04,anchor=.002,robust_floor=1.6)
    tex=refine(raw,rays,**settings)
    tex,tile=fill_walls(tex,rays,original)
    tick(("visible",tile))
    settings.update(all_visible=True,rays=len(rays))
    del rays
    torch.cuda.empty_cache()
    replace_atlas(base,dest/"walk.glb",tex)
    item=audit(seq,src,prev,dest,body,rig,plan,adjusted)
    tick(("fixed",item["errors_px"]))
    ref=dict(version=parent,hash=digest)
    save(dest/"parent.json",ref)
    info.update(source=digest,output=sha(dest/"walk.glb"),fixed=len(frozen),tile=tile,
                views=32,period=seq.period,threshold=28,remap=sha(dest/"openings.npz"))
    save(dest/"corrective.json",dict(parent=ref,guard=bounds,openings=info,attachment=item,
         replay_px=error,texture=settings,mean_px=float(np.linalg.norm(adjusted,axis=-1).mean()),
         **{k:meta[k] for k in ("split","options","knots","samples","selected_step")}))
    assess(unit,seq,native(ROOT),angle,rec["bind"],rig,prev,dest,tick,4,True)
    inspect(version+"/"+name,unit,16)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("case")
    parser.add_argument("--version",required=True)
    args=parser.parse_args()
    version,name=args.case.split("/")
    device=os.environ.get("CUDA_VISIBLE_DEVICES")
    throttle(2)
    if device is None:os.environ.pop("CUDA_VISIBLE_DEVICES",None)
    else:os.environ["CUDA_VISIBLE_DEVICES"]=device
    torch.set_num_threads(1)
    run(discover(ASSETS)[name],version,args.version,ARCHER_REGIONS)