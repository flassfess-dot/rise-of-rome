"""Measure transverse intersections on the exported skinned villager, including intermediate poses."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_mesh import crossing_center, intersecting_pairs, part_tags, topology
from render_cycle import coordinates, set_time
from render_rig import open_rig


def inspect(model, camera, subdivisions, epsilon, hits=None):
    if subdivisions < 1:
        raise ValueError("Choose at least one sample per phase")
    scene, mesh, arm = open_rig(model, 1000)
    mesh.data.calc_loop_triangles()
    faces = np.array([tuple(t.vertices) for t in mesh.data.loop_triangles], dtype=np.int32)
    loops = np.array([tuple(t.loops) for t in mesh.data.loop_triangles], dtype=np.int32)
    welded, topo = topology(mesh, faces)
    blue, leg, left = part_tags(mesh, arm, faces, loops)
    rest = coordinates(mesh)
    centers = rest[faces].mean(axis=1)
    upper_hip = (arm.matrix_world @ arm.data.bones["Hips"].head_local).z + .12
    lower = centers[:, 2] < upper_hip
    affected = set()
    rows = []
    n = camera["frames"]
    first_pose = None
    for tick in range(n * subdivisions + 1):
        set_time(scene, tick * camera["frame_ms"] / subdivisions)
        points = coordinates(mesh.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        if tick == 0:
            first_pose = points.copy()
        if tick == n * subdivisions:
            loop_error = float(np.linalg.norm(points - first_pose, axis=1).max())
            break
        a, b = intersecting_pairs(points, faces, welded, epsilon)
        low = lower[a] | lower[b]
        hem = (blue[a] & leg[b]) | (blue[b] & leg[a])
        sides = np.where(leg[a[hem]], a[hem], b[hem])
        row = {"tick": tick, "all": len(a), "lower_body": int(low.sum()),
               "blue_leg": int(hem.sum()), "left": int(left[sides].sum())}
        if tick % subdivisions == 0:
            row["contact_markers_m"] = [crossing_center(points[faces[i]], points[faces[j]])
                                        for i, j in zip(a[hem], b[hem])]
        if hits is not None and len(a):
            affected.update(faces[np.r_[a, b]].ravel().tolist())
        rows.append(row)
    if hits is not None:
        np.save(hits, rest[np.array(sorted(affected), dtype=int)])
    def totals(samples):
        return {k: {"poses": sum(v[k] > 0 for v in samples),
                    "max_pairs": max(v[k] for v in samples)}
                for k in ("all", "lower_body", "blue_leg")}
    return {"glb_sha256": hashlib.sha256(model.read_bytes()).hexdigest(), "blender": bpy.app.version_string,
            "phases": n, "frame_ms": camera["frame_ms"], "samples_per_phase": subdivisions,
            "samples": len(rows), "plane_tolerance_m": epsilon, "lower_body_below_bind_height_m": upper_hip,
            "loop_vertex_error_m": loop_error, "topology": topo, "blue_faces": int(blue.sum()),
            "warm_leg_faces": int(leg.sum()), "keys": totals(rows[::subdivisions]), "cycle": totals(rows),
            "rows": rows}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("camera", type=Path)
    cli.add_argument("report", type=Path)
    cli.add_argument("--substeps", type=int, default=8)
    cli.add_argument("--epsilon", type=float, default=.000001)
    cli.add_argument("--hits", type=Path, help="Rest positions involved in a transverse intersection")
    cli.add_argument("--require-clear", action="store_true")
    args = cli.parse_args(sys.argv[sys.argv.index("--") + 1:])
    report = inspect(args.model.resolve(), json.loads(args.camera.read_bytes()), args.substeps, args.epsilon, args.hits)
    args.report.parent.mkdir(exist_ok=True, parents=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("CLOTH", json.dumps(report["keys"]), json.dumps(report["cycle"]), flush=True)
    if args.require_clear and (report["cycle"]["lower_body"]["poses"] or report["loop_vertex_error_m"] > .00001):
        raise ValueError("The exported walk failed its lower-body intersection or loop test")
