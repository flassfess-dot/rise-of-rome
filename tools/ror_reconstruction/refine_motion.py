"""Screen full cycles at 128 samples per key. Confirm suspect instants on the imported mesh."""
import argparse
import json
import os
import re
import subprocess

from night_worker import BLENDER,HERE,save,sha,throttle
from refine_source import ROOT,discover,ASSETS,PixelCentre,output_folder
from refine_suite import verified


def validate(record,digest,period):
    if not record:return None
    samples=128*period
    flagged=record["times"]
    confirmed=record["blender"]
    checks=dict(confirmed)
    if (record["digest"]!=digest or record["samples"]!=samples
            or not 0<=record["replay"]<=.008 or not 0<=len(flagged)<=record["count"]
            or bool(flagged)!=bool(record["count"]) or flagged!=sorted(set(flagged))
            or len(checks)!=len(confirmed) or any(t<0 or t>=samples for t in set(flagged)|set(checks))
            or any(not isinstance(n,int) or n<0 for n in checks.values()) or (flagged and not checks)):
        raise ValueError("Invalid high-rate scan")
    return dict(glb=digest,samples=samples,flagged=len(flagged),checks=len(checks),
                hits=sum(n>0 for n in checks.values()),pairs=sum(checks.values()),
                partial=not set(flagged).issubset(checks),
                positions=[t for t,n in confirmed if n],replay_px=record["replay"])


def result(root,digest,period):
    if not re.fullmatch(r"[a-f0-9]{64}",digest):raise ValueError("Invalid digest")
    path=root/"motion_checks"/(digest+".json")
    if not path.is_file():return None
    return validate(json.loads(path.read_bytes()),digest,period)


def inspect(src,ms,times):
    if not times:return []
    task=[str(BLENDER),"--background","--factory-startup","--threads","1","--python-exit-code","1",
          "--python",str(HERE/"refine_motion_blender.py"),"--",str(src),str(ms),json.dumps(times)]
    run=subprocess.run(task,check=True,stdout=subprocess.PIPE,encoding="utf-8",errors="replace")
    out,=[json.loads(line.split("=",1)[1]) for line in run.stdout.splitlines() if line.startswith("MOTION_RESULT=")]
    if [t for t,n in out]!=times:raise ValueError("Blender sample mismatch")
    return out


def scan(k,unit,version,compare=None,limit=48):
    import numpy as np
    from refine_deform import replay_error
    from refine_impact import sweep
    from refine_fit import Skin
    from refine_polish import load_surface
    name=unit.name
    src=output_folder(version,name)
    if not verified(src):raise ValueError("Incomplete export")
    digest=sha(src/"walk.glb")
    root=ROOT/"experiments"
    path=root/"motion_checks"/(digest+".json")
    path.parent.mkdir(parents=True,exist_ok=True)
    seq=PixelCentre(unit)
    extra=[]
    if compare:
        old=output_folder(compare,name)
        if not verified(old):raise ValueError("Incomplete previous export")
        prior=result(root,sha(old/"walk.glb"),seq.period)
        if prior:extra=prior["positions"]
    if path.exists():
        record=json.loads(path.read_bytes())
        validate(record,digest,seq.period)
    else:
        scale=seq.orbit.meters_per_pixel
        surface=load_surface(src,scale)
        skin=Skin.load(src/"skin.npz")
        if (src/"correction.npz").exists():
            with np.load(src/"correction.npz") as pack:
                shape=pack["shape"]
                points=pack["points"]
                if not np.array_equal(pack["base"],surface.vertices):raise ValueError("Surface changed")
        else:
            shape=None
            points=skin.points(surface.vertices)
        err=replay_error(src/"walk.glb",surface,scale,points)
        if not err<=.008:raise ValueError("Animation mismatch")
        pairs=sweep(k,surface,skin,shape,128)
        record=dict(name=name,version=version,digest=digest,replay=err,samples=128*seq.period,
                    count=len(pairs),times=np.unique(pairs[:,0]).tolist(),blender=[])
    suspect=record["times"]
    if limit and len(suspect)>limit:
        suspect=[suspect[i] for i in np.linspace(0,len(suspect)-1,limit,dtype=int)]
    known=dict(record["blender"])
    requested=sorted((set(suspect)|set(extra))-set(known))
    if requested or not path.is_file():
        for i in range(0,len(requested),512):
            known.update(inspect(src,unit.ms,requested[i:i+512]))
        record["blender"]=[list(t) for t in sorted(known.items())]
        validate(record,digest,seq.period)
        if digest!=sha(src/"walk.glb"):raise ValueError("File changed during scan")
        pending=path.with_suffix(".build.json")
        save(pending,record)
        pending.replace(path)
    return validate(record,digest,seq.period)


if __name__=="__main__":
    import torch
    from refine_contours import Kernels
    parser=argparse.ArgumentParser()
    parser.add_argument("--limit",type=int,default=48,help="Maximum suspect instants for Blender per file. Use 0 for all")
    parser.add_argument("--compare",help="Recheck the known problem instants from this earlier review")
    parser.add_argument("cases",nargs="+",help="version/name")
    args=parser.parse_args()
    if args.limit<0:parser.error("Nonnegative limit required")
    device=os.environ.get("CUDA_VISIBLE_DEVICES")
    throttle(1)
    if device is None:os.environ.pop("CUDA_VISIBLE_DEVICES",None)
    else:os.environ["CUDA_VISIBLE_DEVICES"]=device
    torch.set_num_threads(1)
    k=Kernels()
    units=discover(ASSETS)
    previous={}
    if args.compare:
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,40}",args.compare):parser.error("Invalid review name")
        previous=json.loads((ROOT/"experiments"/("review_"+args.compare+".json")).read_bytes())["variants"]
    for case in args.cases:
        version,name=case.split("/")
        prior=previous[name][-1]["version"] if previous else None
        print(case,scan(k,units[name],version,prior,args.limit),flush=True)
        torch.cuda.empty_cache()