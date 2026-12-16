"""Cache imported Blender poses for GPU screening. Recheck all keys using Blender BVH."""
from pathlib import Path
import json
import sys

import bpy
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit_mesh import topology,intersecting_pairs
from refine_correct_glb import ReplayCheck
from render_cycle import coordinates,set_time
from render_rig import open_rig


def collect(folder,work,n,ms,steps):
    scene,mesh,arm=open_rig(folder/"walk.glb",1000,corrective=True)
    rest=coordinates(mesh)
    replay=ReplayCheck(folder,mesh,rest,n,steps)
    mesh.data.calc_loop_triangles()
    faces=np.array([tuple(t.vertices) for t in mesh.data.loop_triangles],dtype=np.int32)
    welded,topo=topology(mesh,faces)
    hits,_=intersecting_pairs(rest,faces,welded,.000001)
    topo["rest_crossing_pairs"]=int(len(hits))
    if (len(hits) or topo["boundary_edges"] or topo["edges_over_two_faces"]
            or topo["rest_area_under_1e-12_m2"]):raise ValueError("Check imported topology")
    vertex,order=np.unique(replay.indices,return_index=True)
    if (not np.array_equal(vertex,np.arange(len(order))) or
            len(order)!=topo["vertices_after_weld"]):raise ValueError("UV seam mismatch")
    np.save(work/"faces.npy",replay.indices[faces])
    data=np.lib.format.open_memmap(work/"positions.npy",mode="w+",dtype=np.float32,
                                   shape=(n*steps,len(order),3))
    graph=bpy.context.evaluated_depsgraph_get()
    keys=[]
    seam=0.
    for k in range(n*steps+1):
        set_time(scene,k*ms/steps)
        points=coordinates(mesh.evaluated_get(graph))
        if not np.isfinite(points).all():raise ValueError("Nonfinite pose")
        replay.sample(k,points)
        if not k:first=points.copy()
        if k==n*steps:
            loop=float(np.linalg.norm(first-points,axis=1).max())
            break
        if k%steps==0:
            pairs,_=intersecting_pairs(points,faces,welded,.000001)
            keys.append(len(pairs))
        pos=points[order]
        seam=max(seam,float(np.max(abs(pos[replay.indices]-points))))
        data[k]=pos/replay.scale
    data.flush()
    if seam>.000001 or max(keys) or loop>1.e-5:raise ValueError("Key, seam or closure failure")
    record=dict(topology=topo,bones=len(arm.data.bones),loop_error_m=loop,substeps=steps,
                corrective=replay.result(),blender_keys=keys,seam_m=seam)
    (work/"partial.json").write_text(json.dumps(record),encoding="utf-8")


if __name__=="__main__":
    src,folder,n,ms,steps=sys.argv[sys.argv.index("--")+1:]
    collect(Path(src),Path(folder),int(n),float(ms),int(steps))