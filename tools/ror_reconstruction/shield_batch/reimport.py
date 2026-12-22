"""Sample the GLB with Blender dependency graph, preserving the original fractional timing."""
import sys,json
from pathlib import Path
import numpy as np
import bpy
src,dest,n,dt,steps=sys.argv[sys.argv.index('--')+1:]
sys.path.insert(0,src)
from audit_mesh import topology,intersecting_pairs
from render_cycle import coordinates,set_time
from render_rig import open_rig
from refine_correct_glb import ReplayCheck
folder=Path(dest)
n,dt,steps=int(n),float(dt),int(steps)
scene,mesh,arm=open_rig(folder/'walk.glb',1000,corrective=True)
ref=coordinates(mesh)
check=ReplayCheck(folder,mesh,ref,n,steps)
mesh.data.calc_loop_triangles()
faces=np.array([tuple(t.vertices) for t in mesh.data.loop_triangles],dtype=np.int32)
welded,topo=topology(mesh,faces)
topo["rest_crossing_pairs"]=int(len(intersecting_pairs(ref,faces,welded,.000001)[0]))
m=np.load(folder/'parts.npz')
if not np.array_equal(check.indices[faces],m['f']):
    def signature(f):
        f=np.sort(f,axis=1)
        return f[np.lexsort(f.T)]
    if not np.array_equal(signature(check.indices[faces]),signature(m['f'])): raise ValueError('Faces changed')
out=np.lib.format.open_memmap(folder/'blender.npy',mode="w+",dtype=np.float32,shape=(n*steps,len(m['v']),3))
grid=[]
for k in range(n*steps+1):
    set_time(scene,k*dt/steps)
    pts=coordinates(mesh.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    if not np.isfinite(pts).all():raise ValueError('Invalid positions')
    check.sample(k,pts)
    if not k:first=pts.copy()
    if k==n*steps:break
    out[k,check.indices]=pts
    if not k%steps:
        grid.append(int(len(intersecting_pairs(pts,faces,welded,.000001)[0])))
del out
report=dict(topology=topo,bones=len(arm.data.bones),substeps=steps,keys=grid,dt=dt,
            loop_error_m=float(np.linalg.norm(first-pts,axis=1).max()),corrective=check.result())
(folder/'replay.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
