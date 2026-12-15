"""Audit approved clips more densely, without modifying a scored experiment."""
import argparse
import json
import subprocess
import re
import numpy as np

from night_worker import BLENDER,HERE,save,sha,throttle
from refine_source import ROOT,discover,ASSETS,output_folder
from refine_suite import verified


def result(root,digest,reference,rest):
    """Report the densest replay linked to this GLB. Earlier intervals must agree."""
    if not re.fullmatch(r"[a-f0-9]{64}",digest):raise ValueError("Invalid GLB hash")
    best=None
    for steps in (8,16):
        path=root/"dense"/str(steps)/(digest+".json")
        if not path.is_file():continue
        row=json.loads(path.read_bytes())
        values=row["counts"]
        if (row["glb"]!=digest or row["substeps"]!=steps or row["period"]*4!=len(reference)
                or row["samples"]!=len(reference)*steps//4 or len(values)!=row["samples"]
                or row["rest"]!=rest or not 0.<=row["loop_m"]<=1.e-5
                or any(not isinstance(n,int) or n<0 for n in values)
                or row["peak"]!=max(values) or row["hits"]!=sum(n>0 for n in values)
                or row["total"]!=sum(values) or values[::steps//4]!=reference
                or (best and values[::2]!=best["counts"])):
            raise ValueError(f"Inconsistent intermediate poses for {digest}")
        best=dict(row,path=path.relative_to(root).as_posix())
    if best:best.pop("counts")
    return best


def rest_count(root,topology,digest):
    if "rest_crossing_pairs" in topology:return topology["rest_crossing_pairs"]
    from refine_bind import result as bind_result
    audit=bind_result(root,digest)
    if audit and audit["topology"]==topology:return audit["rest_crossing_pairs"]
    raise ValueError("Missing or incompatible bind check. Run refine_bind.py first.")


def inspect(case,unit,steps):
    if steps not in (8,16):raise ValueError("Use 8 or 16 samples per key")
    src=output_folder(*case.split("/"))
    if not verified(src):raise ValueError("Unverified clip")
    report=json.loads((src/"report.json").read_bytes())
    original=json.loads((src/"geometry.json").read_bytes())
    period=report["registration"]["period"]
    digest=report["hashes"]["walk.glb"]
    rest=rest_count(ROOT/"experiments",original["topology"],digest)
    cache=ROOT/"experiments"/"dense"/str(steps)
    cache.mkdir(parents=True,exist_ok=True)
    file=cache/(digest+".npz")
    if file.exists() and file.with_suffix(".json").exists():
        previous=json.loads(file.with_suffix(".json").read_bytes())
        if previous["cache_hash"]!=sha(file):raise ValueError("Dense replay cache changed")
    if not file.exists():
        pending=file.with_suffix(".build.npz")
        subprocess.run([str(BLENDER),"--background","--factory-startup","--threads","2","--python-exit-code","1",
                        "--python",str(HERE/"refine_dense_blender.py"),"--",str(src),str(period),str(unit.ms),str(steps),str(pending)],
                       check=True,stdout=subprocess.DEVNULL)
        pending.replace(file)
    with np.load(file) as data:
        counts=data["counts"]
        if (len(counts)!=steps*period or len(data["bounds"])!=4*period+1 or
                counts[::steps//4].tolist()!=original["crossing_pairs"] or
                int(data["rest"])!=rest or float(data["error"])>1.e-5):
            raise ValueError(f"Dense replay disagrees with Blender audit for {case}")
        record=dict(case=case,glb=digest,period=period,substeps=steps,rest=int(data["rest"]),
                    hits=int(np.count_nonzero(counts)),total=int(counts.sum()),peak=int(counts.max()),
                    loop_m=float(data["error"]),samples=len(counts),cache_hash=sha(file))
        if (src/"correction.npz").is_file():
            record["corrective"]=json.loads(str(data["corrective"]))
        if (src/"drums.json").is_file():
            record["drums"]=json.loads(str(data["drums"]))
        if (src/"oars.json").is_file():
            record["rowing"]=json.loads(str(data["rowing"]))
    print(record,flush=True)
    save(file.with_suffix(".json"),dict(record,counts=counts.tolist()))
    return record


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cases",nargs="+",help="version/name")
    parser.add_argument("--steps",type=int,choices=(8,16),default=8)
    args=parser.parse_args()
    throttle(2)
    units=discover(ASSETS)
    for case in args.cases:
        inspect(case,units[case.split("/")[1]],args.steps)