"""Compare axillary gaps with sprite pixels and measure true arm clearance on the animated GLBs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh

from measure_cycle import iou, native_projection
from orbit import Orbit
from refine_arms import arm_loop, fit_folds, sections
from rig_gltf import accessor, read_glb, read_mesh
from rig_weights import joint_frames


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def point_segment_sq(a, loop):
    p, e = loop[:-1], np.diff(loop, axis=0)
    delta = a[:, None] - p[None]
    fraction = (np.einsum("abc,bc->ab", delta, e) /
                np.maximum((e * e).sum(1), 1e-20)).clip(0, 1)
    return np.min(np.sum((delta - fraction[:, :, None] * e[None]) ** 2, axis=2))


def loop_gap(first, second):
    a, b = first[:-1], second[:-1]
    da, db = np.diff(first, axis=0), np.diff(second, axis=0)
    relative = b[None] - a[:, None]
    def cross(x, y):
        return x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]
    denom = cross(da[:, None], db[None])
    valid = np.abs(denom) > 1e-14
    divisor = np.where(valid, denom, 1)
    t = cross(relative, db[None]) / divisor
    u = cross(relative, da[:, None]) / divisor
    if np.any(valid & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)):
        return 0.
    return float(np.sqrt(min(point_segment_sq(a, second), point_segment_sq(b, first))))


def mesh_metrics(path, height=1.20):
    tree, data = read_glb(path)
    verts, _, faces, _, _ = read_mesh(path)
    binds = fit_folds(verts, faces, tree, data, .34)
    attr = tree["meshes"][0]["primitives"][0]["attributes"]
    v, first, inv = np.unique(verts, axis=0, return_index=True, return_inverse=True)
    ids = accessor(tree, data, attr["JOINTS_0"])[first]
    weights = accessor(tree, data, attr["WEIGHTS_0"])[first]
    tri = inv[faces]
    r, t = joint_frames(tree, data)
    readings = []
    for phase in range(len(r)):
        moved = ((np.einsum("vkij,vj->vki", r[phase][ids], v) + t[phase][ids]) * weights[:, :, None]).sum(axis=1)
        mesh = trimesh.Trimesh(moved, tri, process=False)
        path2d = mesh.section(plane_normal=[0, 0, 1], plane_origin=[0, 0, height])
        loops = sorted([p[:, :2] for p in path2d.discrete if len(p) > 5],
                       key=lambda p: -np.prod(np.ptp(p, axis=0)))
        gaps = []
        for sign in (1, -1):
            arm = arm_loop(loops, sign)
            gaps.append(0. if arm is None else loop_gap(loops[0], arm))
        readings.append({"phase": phase, "contours": len(loops), "gap_m": gaps,
                         "contours_at_1_33m": len(sections(moved, tri, 1.33))})
    gaps = np.array([s["gap_m"] for s in readings])
    return {"glb_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "section_height_m": height,
            "bind_fold_height_m": {f["side"]: f["base"] for f in binds},
            "phases_with_separate_left_and_right_arms": int((gaps.min(axis=1) > 0).sum()),
            "phases_with_three_disjoint_contours": sum(s["contours"] == 3 and min(s["gap_m"]) > 0 for s in readings),
            "phases_with_joined_shoulders_at_1_33m": sum(s["contours_at_1_33m"] == 1 for s in readings),
            "min_gap_m_each_side_L_R": gaps.min(axis=0).tolist(),
            "median_gap_m_each_side_L_R": np.median(gaps, axis=0).tolist(), "readings": readings}


def internal_gap(mask):
    return ~mask & np.logical_or.accumulate(mask, axis=1) & np.logical_or.accumulate(mask[:, ::-1], axis=1)[:, ::-1]


def axilla_windows(cam, orbit, phase, view):
    # Identical, bone-registered evaluation windows for the original, old rig and revised rig.
    bones = np.array(cam["bone_segments_m"][phase])
    names = cam["bone_names"]
    chest = bones[names.index("Chest"), 0]
    area = np.zeros((orbit.canvas_size, orbit.canvas_size), bool)
    for side in ("L", "R"):
        shoulder = bones[names.index("UpperArm." + side), 0]
        elbow = bones[names.index("Forearm." + side), 0]
        halfway = (shoulder + elbow) / 2
        inward = chest[:2] - halfway[:2]
        halfway[:2] += .053 * inward / np.linalg.norm(inward)
        uv = orbit.basis(view, cam["elevation"])[:2] @ halfway / orbit.meters_per_pixel + orbit.anchor
        col, row = np.rint(uv).astype(int)
        area[max(0, row-12):row+13, max(0, col-6):col+7] = True
    return area


def alpha(path, projection=None):
    with Image.open(path) as im:
        channel = im.getchannel("A")
        if projection:
            shape, affine = projection
            channel = channel.transform(shape, Image.Transform.AFFINE, affine, resample=Image.Resampling.BILINEAR)
        return np.asarray(channel) > 127


def pooled(counts):
    intersection, reference, predicted = map(int, np.sum(counts, axis=0))
    return {"reference_pixels": reference, "predicted_pixels": predicted, "matched_pixels": intersection,
            "iou": intersection / max(1, reference + predicted - intersection),
            "recall": intersection / max(1, reference), "precision": intersection / max(1, predicted)}


def sprite_metrics(cycle, before, after):
    preset = read(cycle / "cycle-input.json")["preset"]
    orbit = Orbit(**preset)
    cameras = [read(folder / "rendered" / "render.json") for folder in (before, after)]
    for folder, cam in zip((before, after), cameras):
        if cam["model_sha256"] != hashlib.sha256((folder / "villager-rig.glb").read_bytes()).hexdigest():
            raise ValueError(f"Stale renders in {folder}")
    projections = [native_projection(preset, cam) for cam in cameras]
    rows = []
    for phase in range(orbit.frames_per_direction):
        for view in range(orbit.directions):
            name = Path(f"{phase:02}") / f"{view:02}.png"
            src = alpha(cycle / "phases" / name.parent / "views" / name.name)
            window = axilla_windows(cameras[0], orbit, phase, view)
            ref_gap = internal_gap(src) & window
            row = {"phase": phase, "view": view}
            for label, folder, proj in zip(("before", "after"), (before, after), projections):
                model = alpha(folder / "rendered" / name, proj)
                gap = internal_gap(model) & window
                row[label] = [int((ref_gap & gap).sum()), int(ref_gap.sum()), int(gap.sum())]
                row[label + "_silhouette"] = float(iou(src, model))
            rows.append(row)
    report = {}
    back = (orbit.front_index + orbit.directions // 2) % orbit.directions
    for label in ("before", "after"):
        report[label] = {"all_views_gap": pooled([r[label] for r in rows]),
                         "rear_nine_views_gap": pooled([r[label] for r in rows if abs(r["view"] - back) <= 4]),
                         "rear_view_gap": pooled([r[label] for r in rows if r["view"] == back]),
                         "full_silhouette_mean_iou": float(np.mean([r[label + "_silhouette"] for r in rows]))}
    return report


def motion_checks(geometry, upper):
    if upper.get("glb_sha256") != geometry["glb_sha256"]:
        raise ValueError("The Blender motion test belongs to a different export")
    phases = len(geometry["readings"])
    walk = upper["walk_keys_and_midpoints"]
    poses = [upper["bind"], *walk, upper["abducted_55_deg"]]
    return {
        "checked_keys_and_midpoints": phases > 0 and len(walk) == phases * 2,
        "arms_clear_of_chest_at_1_20m_every_phase":
            phases > 0 and geometry["phases_with_separate_left_and_right_arms"] == phases
            and min(geometry["min_gap_m_each_side_L_R"]) > upper["tolerance_m"],
        "shoulders_joined_at_1_33m_every_phase":
            phases > 0 and geometry["phases_with_joined_shoulders_at_1_33m"] == phases,
        "no_lateral_chest_or_shoulder_crossings": all(p["crossings"] == 0 for p in poses),
        "no_crossings_involving_an_arm": all(p["all_pairs_involving_an_arm"] == 0 for p in poses),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cycle", type=Path)
    cli.add_argument("before", type=Path)
    cli.add_argument("after", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--motion", type=Path, help="Require clearance on the final GLB using its Blender motion test")
    args = cli.parse_args()
    geom = {k: mesh_metrics(p / "villager-rig.glb") for k,p in (("before", args.before), ("after", args.after))}
    result = {"geometry": geom, "registered_game_views": sprite_metrics(args.cycle, args.before, args.after)}
    if args.motion:
        result["motion_checks"] = motion_checks(geom["after"], read(args.motion))
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k:{a:b for a,b in v.items() if a != "readings"} for k,v in geom.items()}))
    print(json.dumps(result["registered_game_views"]))
    if args.motion:
        failed = [name for name, passed in result["motion_checks"].items() if not passed]
        if failed:
            raise SystemExit("Failed arm motion checks: " + ", ".join(failed))
