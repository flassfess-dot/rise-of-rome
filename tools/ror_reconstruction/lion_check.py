"""Audit the re-imported lion in Blender for nonadjacent triangle crossings and sole height."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_mesh import intersecting_pairs, topology
from render_cycle import coordinates, set_time
from render_rig import open_rig


def inspect(rig, dest, steps):
    binary = rig/"lion-rig.glb"
    fit = json.loads((rig/"fit.json").read_bytes())
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    if digest != fit["model_sha256"]:
        raise ValueError("Stale model")
    scene, mesh, arm = open_rig(binary, 1000)
    mesh.data.calc_loop_triangles()
    faces = np.array([tuple(t.vertices) for t in mesh.data.loop_triangles], dtype=np.int32)
    welded, topo = topology(mesh, faces)
    rest = coordinates(mesh)
    sides=[]
    for group in ("FrontPaw.R","HindPaw.R","FrontPaw.L","HindPaw.L"):
        index=mesh.vertex_groups[group].index
        sides.append(np.array([any(g.group==index and g.weight>.3 for g in v.groups)
                               for v in mesh.data.vertices]))
    n = fit["frames"]
    rows = []
    hits = set()
    contacts = []
    for k in range(n*steps+1):
        set_time(scene, k*fit["frame_ms"]/steps)
        pts = coordinates(mesh.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        if not k:
            first = pts.copy()
        if k == n*steps:
            loop = float(np.max(np.linalg.norm(first-pts, axis=1)))
            break
        a, b = intersecting_pairs(pts, faces, welded, .000001)
        if len(a):
            contacts.append(np.column_stack((np.full(len(a), k), faces[a], faces[b])))
            hits.update(faces[np.r_[a,b]].ravel().tolist())
        rows.append({"tick": k, "pairs": len(a),
                     "soles": [float(pts[m, 2].min()) for m in sides]})
    dest.parent.mkdir(exist_ok=True, parents=True)
    np.save(dest.with_suffix(".npy"), rest[np.array(sorted(hits), dtype=int)])
    if contacts:
        collision = np.vstack(contacts)
        np.savez(dest.with_suffix(".npz"), tick=collision[:, 0], triangles=rest[collision[:, 1:]])
    report = {"glb_sha256": digest, "blender":bpy.app.version_string, "topology":topo,
              "joints":len(arm.data.bones), "frames":n, "samples":len(rows), "substeps":steps,
              "plane_tolerance_m":1e-6, "loop_error_m":loop,
              "keys_with_crossings":sum(x["pairs"]>0 for x in rows[::steps]),
              "samples_with_crossings":sum(x["pairs"]>0 for x in rows),
              "max_pairs":max(x["pairs"] for x in rows)}
    print("LION", report, "HITS", len(hits), flush=True)
    report["rows"] = rows
    dest.write_text(json.dumps(report,indent=2)+"\n", encoding="utf-8")
    if loop > 1.e-5:
        raise ValueError("Walk seam check failed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("rig", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--substeps", type=int, default=8)
    args = cli.parse_args(sys.argv[sys.argv.index("--")+1:])
    inspect(args.rig.resolve(), args.output.resolve(), args.substeps)
