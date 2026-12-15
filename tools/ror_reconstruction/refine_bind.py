"""Audit missing bind-pose measurements for older GLBs without changing their signed reports."""
import json
from pathlib import Path
import sys


def cases(review):
    chosen=set()
    candidates=set(review["candidates"])
    for name,rows in review["variants"].items():
        base=[r for r in rows if r["version"] not in candidates]
        for r in base[-1:]+[z for z in rows if z["version"] in candidates]:
            if "rest_crossing_pairs" not in r["topology"]:
                chosen.add((r["version"],name))
    return sorted(chosen)


def result(root,digest):
    import re
    if not re.fullmatch(r"[a-f0-9]{64}",digest):raise ValueError("Invalid GLB hash")
    path=root/"bind_checks"/(digest+".json")
    if not path.is_file():return None
    status=json.loads(path.read_bytes())
    if status["glb"]!=digest or status["epsilon_m"]!=.000001:raise ValueError("Unrelated rest measurement")
    return status


def blender(plan):
    import hashlib
    import numpy as np
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from render_rig import open_rig
    from render_cycle import coordinates
    from audit_mesh import topology,intersecting_pairs
    for row in json.loads(plan.read_bytes()):
        path=Path(row["file"])
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest!=row["glb"]:raise ValueError(f"Model changed {path}")
        scene,mesh,arm=open_rig(path,1000)
        mesh.data.calc_loop_triangles()
        faces=np.array([tuple(t.vertices) for t in mesh.data.loop_triangles],dtype=np.int32)
        welded,topo=topology(mesh,faces)
        if any(topo.get(k)!=v for k,v in row["topology"].items()):
            raise ValueError(f"Rest topology changed {path}")
        a,b=intersecting_pairs(coordinates(mesh),faces,welded,.000001)
        record=dict(glb=digest,epsilon_m=.000001,topology=topo,rest_crossing_pairs=len(a))
        target=plan.parent/(digest+".json")
        tmp=target.with_suffix(".tmp")
        tmp.write_text(json.dumps(record,indent=2),encoding="utf-8")
        tmp.replace(target)
        print(path.parent.name,len(a),flush=True)


def audit():
    import subprocess
    from night_worker import BLENDER,save,throttle
    from refine_source import ROOT,output_folder
    from refine_suite import verified
    throttle(2)
    root=ROOT/"experiments"
    folder=root/"bind_checks"
    folder.mkdir(exist_ok=True)
    records={}
    for version,name in cases(json.loads((root/"review.json").read_bytes())):
        src=output_folder(version,name)
        if not verified(src):raise ValueError(f"Unverified {src}")
        report=json.loads((src/"report.json").read_bytes())
        key=report["hashes"]["walk.glb"]
        if result(root,key) is None:
            records[key]=dict(file=str(src/"walk.glb"),glb=key,topology=report["topology"])
    print("Previously unmeasured GLBs",len(records),flush=True)
    if not records:return
    plan=folder/"plan.json"
    save(plan,list(records.values()))
    with (folder/"audit.log").open("ab") as log:
        subprocess.run([str(BLENDER),"--background","--factory-startup","--threads","2","--python-exit-code","1",
                        "--python",str(Path(__file__).resolve()),"--",str(plan)],
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    print("Rest pose without crossings",sum(result(root,k)["rest_crossing_pairs"]==0 for k in records),flush=True)


if __name__=="__main__":
    if "--" in sys.argv:blender(Path(sys.argv[sys.argv.index("--")+1]))
    else:audit()