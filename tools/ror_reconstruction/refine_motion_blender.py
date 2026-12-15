"""Sample the imported GLB at specific suspect instants from the CUDA scan."""
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from render_cycle import coordinates,set_time
from render_rig import open_rig
from audit_mesh import topology,intersecting_pairs


def replay(src,ms,times):
    scene,mesh,_=open_rig(src/"walk.glb",1000,corrective=(src/"correction.npz").is_file())
    mesh.data.calc_loop_triangles()
    faces=np.array([tuple(t.vertices) for t in mesh.data.loop_triangles],dtype=np.int32)
    welded,_=topology(mesh,faces)
    out=[]
    deps=bpy.context.evaluated_depsgraph_get()
    for t in times:
        set_time(scene,t*ms/128)
        pts=coordinates(mesh.evaluated_get(deps))
        if not np.isfinite(pts).all():raise ValueError("Nonfinite surface")
        a,_=intersecting_pairs(pts,faces,welded,1.e-6)
        out.append([t,len(a)])
    print("MOTION_RESULT="+json.dumps(out))


if __name__=="__main__":
    folder,ms,times=sys.argv[sys.argv.index("--")+1:]
    replay(Path(folder),float(ms),json.loads(times))