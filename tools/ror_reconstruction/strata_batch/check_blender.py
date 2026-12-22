"""Blender background import. Validate keys, intermediate poses and the last interval."""
from pathlib import Path
import json
import sys

import bpy
import numpy as np

lib, folder, count, dt, mode = sys.argv[sys.argv.index('--')+1:]
sys.path.insert(0, lib)
from render_cycle import coordinates, set_time
from audit_mesh import topology, intersecting_pairs

out = Path(folder)
count, dt = int(count), float(dt)
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.fps = 1000
sc.render.fps_base = 1.
bpy.ops.import_scene.gltf(filepath=str(out/'model.glb'), bone_heuristic='BLENDER', disable_bone_shape=True)
meshes = sorted([m for m in sc.objects if m.type == 'MESH'], key=lambda m: m.name)
info, faces, remap, rest = [], [], [], []
total = 0
for m in meshes:
    m.data.calc_loop_triangles()
    tri = np.array([tuple(t.vertices) for t in m.data.loop_triangles], dtype=np.int32)
    welded, topo = topology(m, tri)
    p = coordinates(m)
    _, ids, inv = np.unique(p.round(6), axis=0, return_index=True, return_inverse=True)
    if not np.array_equal(inv.reshape(-1)[tri], welded):
        raise ValueError(m.name)
    info.append(topo)
    faces.append(welded + total)
    remap.append(ids)
    rest.append(p[ids])
    total += len(ids)
f = np.vstack(faces).astype(np.int32)
graph = bpy.context.evaluated_depsgraph_get()
a, _ = intersecting_pairs(np.vstack(rest), f, f, 1.e-6)
hits, bounds = [], []
for k in range(2*count+1):
    set_time(sc, k*dt/2)
    pose = np.vstack([coordinates(m.evaluated_get(graph))[ids] for m, ids in zip(meshes, remap)])
    if not np.isfinite(pose).all():
        raise ValueError(k)
    if k == 0 or (mode != 'loop' and k == 2*count-2):
        end = pose.copy()
    if k == 2*count:
        break
    x, y = intersecting_pairs(pose, f, f, 1.e-6)
    hits.append(len(x))
    if k % 2 == 0:
        bounds.append(np.stack([pose.min(0), pose.max(0)]).tolist())
arms = [m for m in sc.objects if m.type == 'ARMATURE']
meta = dict(meshes=info, armatures=len(arms), bones=sum(len(m.data.bones) for m in arms),
            rest_pairs=len(a), hits=hits, bounds=bounds,
            end_error=float(np.linalg.norm(end-pose, axis=1).max()))
(out/'geometry.json').write_text(json.dumps(meta, indent=2))
