"""Improve the silhouettes of an existing clean rig preserving its fixed attachments."""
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
from refine_guard_correct import guard
from refine_impact import sweep,windows
from refine_motion import result as motion_result
from refine_pixels import relax
from refine_polish import load_surface
from refine_shape import previous
from refine_source import ASSETS,ROOT,PixelCentre,discover,output_folder
from refine_suite import verified


def update_shapes(src,dest,mesh,scale,initial,shapes):
    """Existing indexed surface, UVs, weights, bind pose and animation channels stay intact."""
    from rig_gltf import read_glb,save_glb,accessor,TO_GLTF
    from scipy.spatial import cKDTree
    tree,raw=read_glb(src)
    binary=bytearray(raw)
    node,=tree["meshes"]
    part,=node["primitives"]
    def get(label):return accessor(tree,binary,part["attributes"][label])
    dist,ids=cKDTree(mesh.vertices).query(get("POSITION")@TO_GLTF/scale)
    if dist.max()>.0004 or len(np.unique(ids))!=len(mesh.vertices):raise ValueError("Vertex mismatch")
    normal=get("NORMAL")
    faces=ids[accessor(tree,binary,part["indices"]).reshape(-1,3)]
    def oriented(f):
        f=np.take_along_axis(f,(f.argmin(1)[:,None]+np.arange(3))%3,axis=1)
        return f[np.lexsort(f.T)]
    if not np.array_equal(oriented(faces),oriented(mesh.faces)):raise ValueError("Mesh mismatch")
    for item,old,q in zip(part["targets"],initial,shapes,strict=True):
        changed=mesh.copy()
        changed.vertices=mesh.vertices+q
        for key,data in [("POSITION",q[ids]@TO_GLTF.T*scale),
                         ("NORMAL",changed.vertex_normals[ids]@TO_GLTF.T-normal)]:
            i=item[key]
            out=accessor(tree,binary,i)
            if key=="POSITION" and not np.allclose(out,old[ids]@TO_GLTF.T*scale,atol=1.e-8,rtol=0.):
                raise ValueError("Changed source controls")
            out[:]=data
            tree["accessors"][i].update(min=out.min(0).tolist(),max=out.max(0).tolist())
    save_glb(tree,binary,dest)


def run(unit,parent,version,steps,cap,queue=False,retry=None):
    start=time.monotonic()
    name=unit.name
    def tick(item):print(name,round(time.monotonic()-start,1),item,flush=True)
    src=output_folder(parent,name)
    dest=output_folder(version,name)
    if dest.exists() and (not queue or (dest/"report.json").exists()):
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
    plan=None
    locked=None
    if "attachment" in meta:
        from refine_attachment import frozen_plan
        plan=frozen_plan(seq,src,mesh,skin,sh,old,meta["attachment"],digest)
        locked=plan["locked"]
        tick(("fixed",plan["kind"],len(plan["rigid"]),len(locked)))
    history=[]
    def record(row):
        history.append(list(row))
        tick(row)
    if retry is not None:
        if plan or queue:raise ValueError("Local retry expects a single plain surface")
        from refine_recover import recover
        trial,repair=recover(seq,mesh,skin,sh,weights,src,digest,output_folder(retry,name),(steps,cap),tick)
    else:
        trial=relax(seq,mesh,skin,sh,meta["options"]["maximum"],record,steps,cap,locked=locked)
    torch.cuda.empty_cache()
    k=Kernels()
    contact=(meta.get("interval") or meta.get("coverage") or {}).get("times",[])
    basket=plan is not None and plan["kind"]=="basket"
    t=windows(np.array(contact)[:,None],seq.period) if contact else []
    # Revert only vertices that create a new contact or exceed the local displacement budget.
    for attempt in range(6):
        adjusted,points,bounds=guard(mesh,skin,trial,tick,gradual=True,reference=sh,locked=locked)
        shifts=np.linalg.norm(points-old,axis=2).max(0)
        deviation=float(shifts.max())
        if not np.isfinite(deviation) or not deviation>0.:raise ValueError("Invalid change")
        torch.cuda.empty_cache()
        hits=sweep(k,mesh,skin,adjusted,128)
        local=sweep(k,mesh,skin,adjusted,1024,times=t) if len(t) else np.empty((0,3),int)
        if basket:
            from refine_impact import split_rigid
            hits,whole=split_rigid(mesh,skin,adjusted,hits,plan["rigid"])
            local,fine=split_rigid(mesh,skin,adjusted,local,plan["rigid"])
            proof=dict(source=contact,check=[int(v)*8 for v in whole]+list(map(int,fine)))
        hits=np.vstack((hits,local))
        if not len(hits) and deviation<=.5:break
        affected=np.union1d(mesh.faces[hits[:,1:]].ravel(),np.flatnonzero(shifts>.5))
        if attempt:
            affected=np.unique(mesh.faces[np.isin(mesh.faces,affected).any(1)])
        tick(("recover",attempt,len(hits),len(affected)))
        trial=adjusted.copy()
        trial[:,affected]=sh[:,affected]
    else:raise ValueError("Repeated contact or excessive displacement")
    tick(("maximum shift",deviation,"samples",seq.period*128,len(t)))
    torch.cuda.empty_cache()
    dest.mkdir(parents=True,exist_ok=queue)
    base=dest/"unpainted.glb"
    update_shapes(src/"walk.glb",base,mesh,scale,sh,adjusted)
    error=replay_error(base,mesh,scale,points)
    if not error<=.008:raise ValueError("Incorrect animation after export")
    rays,raw=samples(seq,angle,base,rows=seq.period,cap=seq.period*32*seq.orbit.canvas_size**2)
    settings=dict(passes=90,diffusion=.04,anchor=.002,robust_floor=1.6)
    tex=refine(raw,rays,**settings)
    settings.update(all_visible=True,rays=len(rays))
    del rays
    torch.cuda.empty_cache()
    replace_atlas(base,dest/"walk.glb",tex)
    skin.save(dest/"skin.npz")
    np.savez(dest/"surface.npz",v=mesh.vertices,f=mesh.faces)
    np.savez(dest/"correction.npz",points=points,base=mesh.vertices,scale=scale,weights=weights,shape=adjusted)
    ref=dict(version=parent,hash=digest)
    save(dest/"parent.json",ref)
    save(dest/"history.json",history)
    fit=dict(steps=steps,cap=cap,maximum_px=deviation,samples=seq.period*128,local=len(t),source=digest,
             output=sha(dest/"walk.glb"),views=32,period=seq.period,times=contact)
    if retry is not None:fit["recovery"]=repair
    extra={}
    if plan:
        from refine_attachment import audit
        item=audit(seq,src,prev,dest,mesh,skin,plan,adjusted)
        fit["fixed"]=len(locked)
        if basket:
            from refine_impact import confirm_rigid
            confirm_rigid(dest,unit.ms,dict(rigid_check=proof))
            fit["rigid_check"]=proof
        if plan["kind"]=="feature":
            from refine_retain import changes
            fit["line"]=changes(seq,src,dest)
            if fit["line"]["lost"]:raise ValueError("Lost thin feature pixels")
        extra["attachment"]=item
        tick(("fixed after export",item["errors_px"]))
    save(dest/"corrective.json",dict(parent=ref,guard=bounds,coverage=fit,**extra,
         replay_px=error,texture=settings,mean_px=float(np.linalg.norm(adjusted,axis=-1).mean()),
         **{k:meta[k] for k in ("split","options","knots","samples","selected_step")}))
    assess(unit,seq,native(ROOT),angle,rec["bind"],skin,prev,dest,tick,4,True)
    if not queue:inspect(version+"/"+name,unit,16)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("case")
    parser.add_argument("--version",required=True)
    parser.add_argument("--queue",action="store_true",help=argparse.SUPPRESS)
    parser.add_argument("--retry",help="Restore local controls from this proposal's parent in degraded projections")
    parser.add_argument("--steps",type=int,default=248)
    parser.add_argument("--cap",type=float,default=.235)
    args=parser.parse_args()
    if not 0.<args.cap<=.4 or args.steps<1:parser.error("Check limits")
    version,name=args.case.split("/")
    device=os.environ.get("CUDA_VISIBLE_DEVICES")
    throttle(2)
    if device is None:os.environ.pop("CUDA_VISIBLE_DEVICES",None)
    else:os.environ["CUDA_VISIBLE_DEVICES"]=device
    torch.set_num_threads(1)
    run(discover(ASSETS)[name],version,args.version,args.steps,args.cap,args.queue,args.retry)