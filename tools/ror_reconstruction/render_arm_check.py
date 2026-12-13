"""Render skinned arms from registered views and from a controlled shoulder-abduction pose."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_rig import game_camera, open_rig, set_time
from render_cycle import coordinates


def abduct(arm, angle):
    arm.animation_data_clear()
    for bone in arm.pose.bones:
        bone.matrix_basis = Matrix.Identity(4)
    bpy.context.view_layer.update()
    world = arm.matrix_world
    for side, sign in (("L", -1), ("R", 1)):
        bone = arm.pose.bones["UpperArm." + side]
        matrix = world @ bone.matrix
        pivot = matrix.translation
        spin = Matrix.Rotation(sign * math.radians(angle), 4, "Y")
        bone.matrix = world.inverted() @ Matrix.Translation(pivot) @ spin @ Matrix.Translation(-pivot) @ matrix
    bpy.context.view_layer.update()


def upper_body_check(scene, mesh, cam, flagged=None):
    from audit_mesh import intersecting_pairs
    rest = coordinates(mesh)
    mesh.data.calc_loop_triangles()
    faces = np.array([tuple(t.vertices) for t in mesh.data.loop_triangles], dtype=np.int32)
    centers = rest[faces].mean(axis=1)
    # This includes the lateral ribcage, axilla, arm and shoulder at bind.
    selected = (centers[:, 2] > 1.03) & (centers[:, 2] < 1.46) & (np.abs(centers[:, 0] + .025) > .070)
    region = faces[selected]
    arm_groups = {g.index for g in mesh.vertex_groups if g.name.startswith(("UpperArm.", "Forearm.", "Hand."))}
    arm_mass = np.array([sum(g.weight for g in vertex.groups if g.group in arm_groups)
                         for vertex in mesh.data.vertices])
    arm_face = arm_mass[faces].mean(axis=1) >= .50
    torso_face = ~arm_face & (centers[:, 2] > .98) & (centers[:, 2] < 1.46)
    _, first, inv = np.unique(rest.round(6), axis=0, return_index=True, return_inverse=True)
    welded = inv[region]
    welded_full = inv[faces]
    edges = np.unique(np.sort(np.concatenate([welded[:, [0, 1]], welded[:, [1, 2]], welded[:, [2, 0]]]), axis=1),axis=0)
    lengths = np.linalg.norm(rest[first[edges[:, 1]]] - rest[first[edges[:, 0]]], axis=1)
    edges = edges[lengths > .002]
    lengths = lengths[lengths > .002]
    def metrics(p):
        extra = {}
        if flagged is None:
            a, b = intersecting_pairs(p, faces, welded_full, .0001)
            contact = (arm_face[a] & torso_face[b]) | (arm_face[b] & torso_face[a])
            extra = {"arm_vs_torso_pairs": int(contact.sum()), "all_pairs_involving_an_arm": int((arm_face[a] | arm_face[b]).sum())}
            hit = int((selected[a] & selected[b]).sum())
        else:
            a, b = intersecting_pairs(p, region, welded, .0001)
            flagged.update(region[np.r_[a,b]].ravel().tolist())
            hit = len(a)
        stretch = np.linalg.norm(p[first[edges[:, 1]]] - p[first[edges[:, 0]]], axis=1) / lengths
        return {**extra, "crossings": hit, "p95_edge_stretch": float(np.quantile(stretch, .95)),
                "edges_stretched_over_50pct": int((stretch > 1.5).sum()), "edges": len(edges)}
    phases = []
    for half in range(cam["frames"] * 2):
        set_time(scene, half * cam["frame_ms"] / 2)
        phases.append(metrics(coordinates(mesh.evaluated_get(bpy.context.evaluated_depsgraph_get()))))
    return metrics, {"bind": metrics(rest), "walk_keys_and_midpoints": phases,
                     "tested_faces": len(region), "tolerance_m": .0001}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("camera", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--full", action="store_true", help="Render the rear view at every phase for a comparison movie")
    cli.add_argument("--sweep", action="store_true", help="Render the progressive shoulder stress test")
    cli.add_argument("--hits", type=Path, help="Write crossing vertex coordinates only")
    args = cli.parse_args(sys.argv[sys.argv.index("--") + 1:])
    cam = json.loads(args.camera.read_text(encoding="utf-8"))
    scene, mesh, arm = open_rig(args.model.resolve(), 1000)
    if args.hits:
        flagged = set()
        measure, checks = upper_body_check(scene, mesh, cam, flagged)
        abduct(arm, 55)
        stress = measure(coordinates(mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())))
        hits = [entry["crossings"] for entry in checks["walk_keys_and_midpoints"]]
        np.savez(args.hits, rest=coordinates(mesh)[np.asarray(sorted(flagged), dtype=int)],
                 walk_hits=hits, stress_hits=stress["crossings"])
        return
    _, take = game_camera(scene, Vector(cam["center_m"]), cam["character_height_m"], cam["elevation"],
                          (cam["width"], cam["height"]), cam["ortho_scale_m"])
    out = args.output.resolve()
    out.mkdir(exist_ok=True, parents=True)
    for phase in (range(cam["frames"]) if args.full else (0, 7, 11, 15, 22, 30, 34, 41)):
        set_time(scene, phase * cam["frame_ms"])
        for view in ((20, 24, 28, 8) if phase in (0, 11, 22, 34) else (24,)):
            take((view - 8) * 360 / 32, out / f"walk-{phase:02}-{view:02}.png")
    measure, check = upper_body_check(scene, mesh, cam)
    check["glb_sha256"] = hashlib.sha256(args.model.read_bytes()).hexdigest()
    abduct(arm, 55)
    _, take = game_camera(scene, Vector(cam['center_m']), cam['character_height_m'], cam['elevation'],
                          (900, cam['height']), cam['ortho_scale_m'] * 900 / cam['height'])
    stress = coordinates(mesh.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    check["abducted_55_deg"] = measure(stress)
    (out / "upper-geometry.json").write_text(json.dumps(check, indent=2) + "\n", encoding="utf-8")
    for angle in (0, 150, 180):
        take(angle, out / f"abducted-{angle}.png")
    scene.display.shading.color_type = "SINGLE"
    scene.display.shading.single_color = (.57, .60, .63)
    take(180, out / "abducted-clay.png")
    if args.sweep:
        for i in range(23):
            abduct(arm, 2.5 * i)
            take(180, out / f"raise-{i:02}.png")


if __name__ == "__main__":
    main()
