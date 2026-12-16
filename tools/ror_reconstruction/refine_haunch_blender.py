"""Cross-check assembly poses between all Blender keyframes plus the exact loop endpoint."""
from pathlib import Path
import json
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))


def imported(rig,model,out,ms):
    from refine_actor_blender import read_scene,coordinates,set_time
    import bpy
    with np.load(rig/"correction.npz") as p:
        scale=float(p["scale"])
        rest=p["base"]*scale
    roles=np.load(rig/"standing.npz")["roles"]
    record=json.loads((model/"split.json").read_bytes())["objects"]
    from refine_actor_roles import ownership
    owners=ownership(roles,rig.name)
    scene,objects,idx=read_scene([model/"assembly.glb"],rest,record,owners)
    graph=bpy.context.evaluated_depsgraph_get()
    rows=np.lib.format.open_memmap(out/"samples.npy",mode="w+",shape=(721,len(rest),3),dtype=np.float32)
    ref=np.load(model/"blender.npy")
    for t in range(721):
        set_time(scene,t*ms/16.)
        v=np.vstack([coordinates(obj.evaluated_get(graph)) for obj in objects])/scale
        rows[t,idx]=v
        if not t%16 and abs(rows[t]-ref[t//16%45]).max()>.001:raise ValueError("Check clock")
        if abs(rows[t,idx]-v).max()>.001:raise ValueError("Split seam")
    rows.flush()


def audit(rig,model,dest):
    import tempfile
    import torch
    from night_worker import save,sha
    from refine_action_bundle import checked
    from refine_cart_views import Kernels,light,gpu
    from refine_contact import detect
    from refine_silhouette_basis import separating_margin
    from refine_silhouette_export import run_blender
    from refine_source import ASSETS,discover
    light()
    unit=discover(ASSETS)[rig.name]
    rec=checked(model,"actors.json")
    if rec["source"]!=sha(rig/"result.json"):raise ValueError("Rig mismatch")
    f=np.load(rig/"surface.npz")["f"]
    dest.mkdir(exist_ok=False,parents=True)
    with tempfile.TemporaryDirectory(dir=dest) as folder:
        run_blender("refine_haunch_blender.py",rig,model,folder,unit.ms)
        pts=np.load(Path(folder)/"samples.npy")
    if not np.isfinite(pts).all():raise ValueError("Invalid positions")
    k=Kernels()
    cells=gpu(f,torch.int32)
    # CUDA reports extremely close triangle pairs conservatively. Replay each
    # candidate with double precision and all separating axes before acceptance.
    minimum=None
    count=0
    for start in range(0,len(pts),32):
        block=pts[start:start+32]
        hits=detect(k,gpu(block),cells).cpu().numpy()
        if not len(hits):continue
        samples=block[hits[:,0,None,None],f[hits[:,1:]]].astype(float)
        gaps=separating_margin(samples[:,0],samples[:,1])
        if not (gaps>0.).all():raise ValueError(f"Unresolved contacts at {start+hits[gaps<=0,0]}")
        minimum=float(min(gaps.min(),minimum if minimum is not None else np.inf))
        count+=len(hits)
    report=dict(model=sha(model/"actors.json"),samples=len(pts),narrow=count,minimum=minimum,
                loop_px=float(abs(pts[0]-pts[-1]).max()),files={})
    save(dest/"dense.json",report)
    print(report,flush=True)


if __name__=="__main__":
    if "--" in sys.argv:
        src,model,out,ms=sys.argv[sys.argv.index("--")+1:]
        imported(Path(src),Path(model),Path(out),float(ms))
    else:
        from refine_source import output_folder
        unit=sys.argv[4] if len(sys.argv)==5 else "chariot_archer"
        audit(*(output_folder(path,unit) for path in sys.argv[1:4]))