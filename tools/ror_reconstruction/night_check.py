"""Reload in Blender background mode. Never start a viewport or a GPU render."""
from pathlib import Path
import json
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_mesh import intersecting_pairs, topology
from render_cycle import coordinates, set_time
from render_rig import open_rig


def inspect(folder, n, dt, steps):
    corrective=(folder/"correction.npz").is_file()
    scene, mesh, arm = open_rig(folder/"walk.glb", 1000,corrective=corrective)
    if corrective:
        from refine_correct_glb import ReplayCheck
        replay=ReplayCheck(folder,mesh,coordinates(mesh),n,steps)
    mesh.data.calc_loop_triangles()
    faces = np.array([tuple(t.vertices) for t in mesh.data.loop_triangles], dtype=np.int32)
    welded, topo = topology(mesh, faces)
    a,b=intersecting_pairs(coordinates(mesh),faces,welded,.000001)
    topo["rest_crossing_pairs"]=int(len(a))
    item=None
    feature=(folder/"feature.json").is_file()
    if (folder/"basket.json").is_file() or feature:
        from refine_carried import Carried
        item=Carried(folder,mesh,faces,welded,feature)
    rolling=None
    if (folder/"axle.json").is_file():
        from refine_rolling_audit import Rolling
        rolling=Rolling(folder,mesh,faces,welded)
    hits = []
    for k in range(n*steps+1):
        set_time(scene, k*dt/steps)
        pts = coordinates(mesh.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        if not np.isfinite(pts).all():
            raise ValueError("Invalid vertex coordinates")
        if rolling is not None:rolling.sample(pts)
        if corrective:replay.sample(k,pts)
        if not k:
            first = pts.copy()
        if k == n*steps:
            loop = float(np.max(np.linalg.norm(first-pts, axis=1)))
            break
        a, b = intersecting_pairs(pts, faces, welded, .000001)
        if rolling is not None:rolling.collisions(a,b)
        hits.append(int(len(a)))
        if item is not None:item.sample(pts,faces,a,b)
    report = dict(topology=topo, bones=len(arm.data.bones), substeps=steps,
                  loop_error_m=loop, crossing_pairs=hits)
    if corrective:report["corrective"]=replay.result()
    if item is not None:report["feature" if feature else "carried"]=item.result()
    if rolling is not None:report["rolling"]=rolling.result()
    (folder/"geometry.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


folder, frames, ms, samples = sys.argv[sys.argv.index("--")+1:]
inspect(Path(folder), int(frames), float(ms), int(samples))
