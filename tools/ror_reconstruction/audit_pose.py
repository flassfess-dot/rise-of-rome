"""Compare 2D pose landmarks on matching game sprites and registered GLB renders."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import mediapipe as mp
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_cloth import read_json, views, visible
from measure_cycle import native_projection

JOINTS = {"shoulders": (11, 12), "elbows": (13, 14), "wrists": (15, 16),
          "hips": (23, 24), "knees": (25, 26), "ankles": (27, 28)}


def detect(landmarker, im):
    rgb = visible(im).resize((344, 344), Image.Resampling.BILINEAR)
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(rgb).copy()))
    if not result.pose_landmarks:
        return None
    return np.array([[p.x * im.width, p.y * im.height, p.visibility, p.presence]
                     for p in result.pose_landmarks[0]])


def summarize(errors):
    if not errors:
        return {"points": 0}
    return {"points": len(errors), "median": float(np.median(errors)), "p95": float(np.quantile(errors, .95))}


def measure(cycle, rig, model, output, phase_stride, view_stride):
    setup = read_json(cycle / "cycle-input.json")["preset"]
    cameras = [read_json(p / "rendered" / "render.json") for p in (cycle, rig)]
    digest = hashlib.sha256((rig / "villager-rig.glb").read_bytes()).hexdigest()
    if digest != cameras[1]["model_sha256"]:
        raise ValueError("The reference renders belong to another GLB")
    maps = [native_projection(setup, c) for c in cameras]
    options = mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(
        model_asset_buffer=model.read_bytes()), running_mode=mp.tasks.vision.RunningMode.IMAGE)
    rows, errors = [], {part: [] for part in JOINTS}
    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
        for phase in range(0, cameras[1]["frames"], phase_stride):
            for view in range(0, cameras[1]["directions"], view_stride):
                source, _, posed = views(cycle, rig, phase, view, maps)
                first, second = detect(landmarker, source), detect(landmarker, posed)
                row = {"phase": phase, "view": view, "source_found": first is not None, "rig_found": second is not None}
                if first is not None and second is not None:
                    _, y0, _, y1 = source.getchannel("A").point(lambda a: 255 if a > 127 else 0).getbbox()
                    reliable = (first[:, 2:].min(axis=1) >= .65) & (second[:, 2:].min(axis=1) >= .65)
                    residual = np.linalg.norm(first[:, :2] - second[:, :2], axis=1) / (y1 - y0)
                    for name, ids in JOINTS.items():
                        distances = [float(residual[i]) for i in ids if reliable[i]]
                        errors[name].extend(distances)
                rows.append(row)
            if phase % 5 == 0:
                print(f"Pose phase {phase + 1}/{cameras[1]['frames']}", flush=True)
    paired = sum(r["source_found"] and r["rig_found"] for r in rows)
    report = {"glb_sha256": digest, "weights_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
              "mediapipe": mp.__version__, "pairs": len(rows), "paired_detections": paired,
              "source_detections": sum(r["source_found"] for r in rows),
              "rig_detections": sum(r["rig_found"] for r in rows), "min_joint_visibility_and_presence": .65,
              "error_unit": "Euclidean image distance / game sprite silhouette height",
              "all_joints": summarize([v for group in errors.values() for v in group]),
              "per_joint": {part: summarize(group) for part, group in errors.items()}}
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps({**report, "detections": rows}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cycle", type=Path)
    cli.add_argument("rig", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--phase-stride", type=int, default=1)
    cli.add_argument("--view-stride", type=int, default=1)
    args = cli.parse_args()
    if min(args.phase_stride, args.view_stride) < 1:
        cli.error("Strides must be positive")
    measure(args.cycle, args.rig, args.model, args.output, args.phase_stride, args.view_stride)
