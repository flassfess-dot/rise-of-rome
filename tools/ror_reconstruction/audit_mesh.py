"""Inspect the animated GLB at the authored walk keys in Blender (read-only)."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import intersect_ray_tri

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_cycle import coordinates, set_time
from render_rig import open_rig


def topology(mesh, faces):
    rest = coordinates(mesh)
    _, welded = np.unique(rest.round(6), axis=0, return_inverse=True)
    welded_faces = welded[faces]
    edges = np.sort(np.concatenate([welded_faces[:, [0, 1]], welded_faces[:, [1, 2]],
                                    welded_faces[:, [2, 0]]]), axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    neighbors = [[] for _ in range(int(welded.max()) + 1)]
    for a, b in edges:
        neighbors[a].append(b)
        neighbors[b].append(a)
    visited = set()
    sizes = []
    for start in range(len(neighbors)):
        if start in visited:
            continue
        visited.add(start)
        stack, size = [start], 0
        while stack:
            v = stack.pop()
            size += 1
            for other in neighbors[v]:
                if other not in visited:
                    visited.add(other)
                    stack.append(other)
        sizes.append(size)
    tri = rest[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    return welded_faces, {"weld_tolerance_decimal_places_m": 6, "vertices_after_weld": len(neighbors),
                          "component_vertices": sorted(sizes, reverse=True), "faces": len(faces),
                          "boundary_edges": int((counts == 1).sum()),
                          "edges_over_two_faces": int((counts > 2).sum()),
                          "rest_area_under_1e-12_m2": int((area < 1e-12).sum())}


def part_tags(mesh, arm, faces, loops):
    material, = mesh.data.materials
    texture, = [n.image for n in material.node_tree.nodes if n.type == "TEX_IMAGE"]
    width, height = texture.size
    pixels = np.empty(width * height * 4, np.float32)
    texture.pixels.foreach_get(pixels)
    pixels = pixels.reshape(height, width, 4)
    layer = mesh.data.uv_layers.active.data
    coords = np.empty(len(layer) * 2, np.float32)
    layer.foreach_get("uv", coords)
    uv = coords.reshape(-1, 2)[loops].mean(axis=1)
    xy = np.clip((uv * [width, height]).astype(int), [0, 0], [width - 1, height - 1])
    linear = pixels[xy[:, 1], xy[:, 0], :3]
    rgb = np.where(linear < .0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - .055)
    r, g, b = rgb.T
    blue = (b > 1.25 * r) & (b > 1.15 * g) & (b - r > 12 / 255)
    leg_groups = {g.index for g in mesh.vertex_groups if g.name.startswith(("Thigh", "Shin", "Foot", "Toe"))}
    strength = np.array([sum(g.weight for g in v.groups if g.group in leg_groups) for v in mesh.data.vertices])
    hip_z = (arm.matrix_world @ arm.data.bones["Hips"].head_local).z
    lower = coordinates(mesh)[faces, 2].mean(axis=1) < hip_z - .07
    leg = lower & (strength[faces].mean(axis=1) >= .55) & (r > 1.12 * b) & (r > 1.02 * g)
    left_groups = {g.index for g in mesh.vertex_groups if g.index in leg_groups and g.name.endswith(".L")}
    left_strength = np.array([sum(g.weight for g in v.groups if g.group in left_groups) for v in mesh.data.vertices])
    left = 2 * left_strength[faces].mean(axis=1) > strength[faces].mean(axis=1)
    return blue, leg, left


def plane_straddles(first, second, epsilon):
    normal = np.cross(first[:, 1] - first[:, 0], first[:, 2] - first[:, 0])
    length = np.linalg.norm(normal, axis=1)
    signed = np.einsum("pvc,pc->pv", second - first[:, :1], normal)
    return (signed.min(axis=1) < -epsilon * length) & (signed.max(axis=1) > epsilon * length)


def crossing_center(first, second):
    hits = []
    for surface, edges in ((first, second), (second, first)):
        triangle = [Vector(v) for v in surface]
        for i in range(3):
            start = Vector(edges[i])
            step = Vector(edges[(i + 1) % 3]) - start
            point = intersect_ray_tri(*triangle, step.normalized(), start, True)
            if point is not None and (point - start).length <= step.length + 1e-6:
                hits.append(tuple(point))
    if not hits:
        raise ValueError("Missing position for a transverse intersection")
    return np.mean(hits, axis=0).round(6).tolist()


def intersecting_pairs(points, faces, welded, epsilon):
    tree = BVHTree.FromPolygons(points, faces, all_triangles=True)
    pairs = np.asarray(tree.overlap(tree), dtype=np.int32).reshape(-1, 2)
    a, b = pairs[pairs[:, 0] < pairs[:, 1]].T
    adjacent = (welded[a, :, None] == welded[b, None, :]).any(axis=(1, 2))
    a, b = a[~adjacent], b[~adjacent]
    first, second = points[faces[a]], points[faces[b]]
    hit = plane_straddles(first, second, epsilon) & plane_straddles(second, first, epsilon)
    return a[hit], b[hit]


def crossings(points, faces, welded, blue, leg, left, epsilon):
    a, b = intersecting_pairs(points, faces, welded, epsilon)
    hem_leg = (blue[a] & leg[b]) | (leg[a] & blue[b])
    leg_ids = np.where(leg[a[hem_leg]], a[hem_leg], b[hem_leg])
    markers = [crossing_center(points[faces[i]], points[faces[j]]) for i, j in zip(a[hem_leg], b[hem_leg])]
    return {"blue_vs_left_leg_pairs": int(left[leg_ids].sum()), "blue_vs_leg_centers_m": markers,
            "crossing_pairs": len(a), "affected_faces": len(np.unique(np.r_[a, b])),
            "blue_vs_leg_pairs": int(hem_leg.sum()),
            "blue_vs_leg_face_pairs": np.column_stack((a[hem_leg], b[hem_leg])).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rig", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--compare", type=Path, help="Compare world-space vertex positions of a normalized GLB")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    model = (args.rig / "villager-rig.glb").resolve()
    camera = json.loads((args.rig / "rendered" / "render.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    if digest != camera["model_sha256"]:
        raise ValueError("The reference renders belong to another GLB")
    scene, mesh, arm = open_rig(model, 1000)
    mesh.data.calc_loop_triangles()
    faces = np.array([tuple(t.vertices) for t in mesh.data.loop_triangles], dtype=np.int32)
    loops = np.array([tuple(t.loops) for t in mesh.data.loop_triangles], dtype=np.int32)
    welded, topo = topology(mesh, faces)
    blue, leg, left = part_tags(mesh, arm, faces, loops)
    epsilon = .0001
    phases, midpoints, reference_points = [], [], []
    for phase in range(camera["frames"]):
        for fraction, samples in ((0, phases), (.5, midpoints)):
            time_ms = (phase + fraction) * camera["frame_ms"]
            set_time(scene, time_ms)
            points = coordinates(mesh.evaluated_get(bpy.context.evaluated_depsgraph_get()))
            samples.append(crossings(points, faces, welded, blue, leg, left, epsilon))
            if args.compare:
                reference_points.append((time_ms, points))
    report = {"glb_sha256": digest, "blender": bpy.app.version_string, "topology": topo,
              "plane_tolerance_m": epsilon, "blue_faces_by_atlas": int(blue.sum()),
              "warm_leg_faces_by_atlas_height_weights": int(leg.sum()), "phases": phases,
              "halfway_after_each_phase": midpoints,
              "rest": crossings(coordinates(mesh), faces, welded, blue, leg, left, epsilon)}
    if args.compare:
        scene, mesh, _ = open_rig(args.compare.resolve(), 1000)
        shifts = []
        for time_ms, reference in reference_points:
            set_time(scene, time_ms)
            candidate = coordinates(mesh.evaluated_get(bpy.context.evaluated_depsgraph_get()))
            if candidate.shape != reference.shape:
                raise ValueError("The vertex counts differ")
            shifts.append(float(np.linalg.norm(candidate - reference, axis=1).max()))
        report["compared_export"] = {"sha256": hashlib.sha256(args.compare.read_bytes()).hexdigest(),
                                     "maximum_vertex_displacement_m": max(shifts),
                                     "phases": camera["frames"], "samples_including_midpoints": len(shifts)}
        if max(shifts) > 1e-6:
            raise ValueError(f"The normalized GLB moved vertices by {max(shifts)} m")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Triangle pairs by pose", [p["crossing_pairs"] for p in phases])
    print("Blue/leg pairs by pose", [p["blue_vs_leg_pairs"] for p in phases])


if __name__ == "__main__":
    main()
