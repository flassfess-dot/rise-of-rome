"""Blender background import. Sample every key and each intermediate interval."""
from pathlib import Path
import numpy as np
import sys,json,bpy
lib,path,folder,steps,dt=sys.argv[sys.argv.index('--')+1:]
sys.path.insert(0,lib)
from render_cycle import coordinates,set_time
from audit_mesh import topology,intersecting_pairs
out=Path(folder)
steps,dt=int(steps),float(dt)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc=bpy.context.scene
sc.render.fps=1000
sc.render.fps_base=1.
bpy.ops.import_scene.gltf(filepath=path,bone_heuristic='BLENDER',disable_bone_shape=True)
meshes=sorted([m for m in sc.objects if m.type=='MESH'],key=lambda m:m.name)
meta={}
tri=[];remap=[];rest=[];total=0
for m in meshes:
    m.data.calc_loop_triangles()
    faces=np.array([tuple(t.vertices) for t in m.data.loop_triangles],dtype=np.int32)
    welded,topo=topology(m,faces)
    p=coordinates(m)
    _,indices,inv=np.unique(p.round(6),axis=0,return_index=True,return_inverse=True)
    inv=inv.reshape(-1)
    if not np.array_equal(inv[faces],welded):raise ValueError(m.name)
    meta[m.name]=dict(i=total,j=total+len(indices),topology=topo)
    tri.append(welded+total)
    remap.append(indices)
    rest.append(p[indices])
    total+=len(indices)
tri=np.vstack(tri).astype(np.int32)
rest=np.vstack(rest)
np.savez(out/'mesh.npz',v=rest,f=tri)
a,b=intersecting_pairs(rest,tri,tri,1.e-6)
graph=bpy.context.evaluated_depsgraph_get()
data=np.lib.format.open_memmap(out/'motion.npy',mode='w+',dtype=np.float32,shape=(45*steps,total,3))
check=[]
for k in range(45*steps+1):
    set_time(sc,k*dt/steps)
    pose=np.vstack([coordinates(m.evaluated_get(graph))[ids] for m,ids in zip(meshes,remap)])
    if not np.isfinite(pose).all():raise ValueError(k)
    if k==45*steps:break
    data[k]=pose
    if not k%steps:
        x,y=intersecting_pairs(pose,tri,tri,1.e-6)
        check.append(len(x))
meta=dict(meshes=meta,armatures=len([m for m in sc.objects if m.type=='ARMATURE']),rest_pairs=len(a),
    blender_keys=check,loop=float(np.linalg.norm(data[0]-pose,axis=1).max()),steps=steps,dt=dt)
(out/'report.json').write_text(json.dumps(meta,indent=2))
