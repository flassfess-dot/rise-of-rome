"""Independently replay an assembled, newly separated chariot and retain dual motion reports."""
import argparse
import shutil
import numpy as np

from night_hull import native
from night_review import playback
from night_worker import save,sha,throttle
from refine_action_bundle import checked
from refine_motion import inspect
from refine_phase_motion import replay,summary
from refine_silhouette_export import dense_import
from refine_silhouette_fit import read
from refine_silhouette_publish import evaluate
from refine_source import ASSETS,ROOT,PixelCentre,discover,output_folder
from refine_tail_export import assembly
from refine_waist_sources import UNITS
from rig_gltf import read_mesh


def run(src,fit,paint,dest,unit):
    old=checked(src,"result.json")
    detail=checked(fit,"fit.json")
    color=checked(paint,"paint.json")
    if (not detail["final"] or color["source"]!=sha(src/"result.json")
            or color["fit"]!=sha(fit/"fit.json") or detail["source"]!=color["source"]
            or max(detail["clearance"])>=1. or min(detail["clearance"])<=0.):
        raise ValueError("Check geometry and atlas")
    dest.mkdir(exist_ok=False,parents=True)
    for f in color["files"]:
        if f not in ("surface.glb","empty.npy","skeleton.glb"):shutil.copyfile(paint/f,dest/f)
    files=("surface.npz","skin.npz","correction.npz")
    if any(sha(fit/key)!=sha(dest/key) for key in files):raise ValueError("Changed poses")
    with np.load(dest/"groups.npz") as data:ids,weld=data["group"],data["weld"]
    _,_,tri,_,tex=read_mesh(dest/"walk.glb")
    assembly(src,dest,unit,tex,np.load(paint/"empty.npy"),ids,weld,tri,extra=["Shafts"])
    print("assembled",read(dest/"assembly.json")["minimum"],flush=True)
    seq=PixelCentre(unit)
    extra=inspect(dest,unit.ms,detail["verify"])
    if any(n for _,n in extra):raise ValueError("Check suspect subframes")
    save(dest/"additional.json",dict(samples=extra))
    dense_import(dest,seq,unit)
    geo=read(dest/"geometry.json")
    if (len(geo["crossing_pairs"])!=720 or max(geo["crossing_pairs"])
            or geo["topology"]["rest_crossing_pairs"] or geo["loop_error_m"]>1.e-5
            or geo["bones"]!=read(dest/"assembly.json")["joints"] or geo["corrective"]["position_error_px"]>.008
            or geo["rolling"]["rigid_error_px"]>.001 or any(geo["rolling"]["max_pairs"])
            or geo["rolling"]["axis_dot"]<.9999):
        raise ValueError("Failed import")
    print("checked",len(geo["crossing_pairs"]),len(extra),flush=True)
    prior=np.asarray(read(src/"scores.json")["values"])[:,:,1]
    result=np.empty_like(prior)
    data=replay(native(ROOT),seq,playback(src/"walk.glb"),playback(dest/"walk.glb"),prior,result,retopology=True)
    values=np.stack([prior,result],2)
    stats=evaluate(values)
    save(dest/"scores.json",dict(values=values.tolist()))
    np.save(dest/"transitions.npy",data)
    record=dict(name=src.name,source=old["files"]["assembly.glb"],parent=src.parent.name,
                rig=dest.parent.name,fit=sha(fit/"fit.json"),paint=sha(paint/"paint.json"),
                summary=stats,temporal=dict(all=summary(data),seam=summary(data[:,[-1]])),driver=old["driver"])
    save(dest/"result.json",dict(record,files={p.name:sha(p) for p in dest.iterdir() if p.is_file()}))
    print(unit.name,stats,record["temporal"]["all"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("src","fit","paint","dest"):parser.add_argument(arg)
    parser.add_argument("name",choices=UNITS)
    args=parser.parse_args()
    throttle(2)
    unit=discover(ASSETS)[args.name]
    run(*(output_folder(path,args.name) for path in (args.src,args.fit,args.paint,args.dest)),unit)