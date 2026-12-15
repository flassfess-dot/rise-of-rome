"""Blender-only dense intersection audit with optional quarter-pose diagnostics."""
from pathlib import Path
import sys
import json
import bpy
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from render_cycle import coordinates,set_time
from render_rig import open_rig
from audit_mesh import topology,intersecting_pairs


def sample(src,n,ms,steps,cache):
    corrective=(src/"correction.npz").is_file()
    scene,mesh,arm=open_rig(src/"walk.glb",1000,corrective=corrective)
    if corrective:
        from refine_correct_glb import ReplayCheck
        replay=ReplayCheck(src,mesh,coordinates(mesh),n,steps)
    mesh.data.calc_loop_triangles()
    faces=np.array([tuple(t.vertices) for t in mesh.data.loop_triangles],dtype=np.int32)
    loops=np.array([tuple(t.loops) for t in mesh.data.loop_triangles],dtype=np.int32)
    welded,topo=topology(mesh,faces)
    layer=mesh.data.uv_layers.active.data
    uv=np.empty(len(layer)*2,np.float32)
    layer.foreach_get("uv",uv)
    uv=uv.reshape(-1,2)[loops]
    uv[:,:,1]=1-uv[:,:,1]
    rest=coordinates(mesh)
    rowing=None
    if (src/"oars.json").is_file():
        from refine_rowing_audit import Rowing
        rowing=Rowing(src,rest,faces,topo)
    drums=None
    if (src/"drums.json").is_file():
        from refine_drum_audit import Drums
        drums=Drums(src,mesh,faces,welded)
    threshold=1.e-6
    base=len(intersecting_pairs(rest,faces,welded,threshold)[0])
    counts=[]
    points=[]
    contacts=[]
    deps=bpy.context.evaluated_depsgraph_get()
    for k in range(n*steps+1):
        set_time(scene,k*ms/steps)
        p=coordinates(mesh.evaluated_get(deps))
        if not np.isfinite(p).all():raise ValueError("Nonfinite mesh")
        if corrective:replay.sample(k,p)
        if drums is not None:drums.sample(p)
        if k==n*steps:
            error=float(np.linalg.norm(p-points[0],axis=1).max())
            if error>1.e-5:raise ValueError("Animation does not loop")
            break
        a,b=intersecting_pairs(p,faces,welded,threshold)
        counts.append(len(a))
        if rowing is not None:rowing.sample(p)
        if k%(steps//4)==0:
            points.append(p.astype(np.float32))
            contacts.append(np.unique(np.r_[a,b]))
    extra={"rowing":json.dumps(rowing.result())} if rowing is not None else {}
    if drums is not None:extra["drums"]=json.dumps(drums.result())
    if corrective:extra["corrective"]=json.dumps(replay.result())
    np.savez(cache,**extra,points=points,faces=faces,uv=uv,contacts=np.concatenate(contacts),
             bounds=np.cumsum([0]+list(map(len,contacts))),counts=counts,rest=base,error=error)


if __name__=="__main__":
    src,n,ms,steps,cache=sys.argv[sys.argv.index("--")+1:]
    sample(Path(src),int(n),float(ms),int(steps),Path(cache))