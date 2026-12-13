"""Reconstruct every phase from all registered angles, sharing the camera across the cycle."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

import torch

from orbit import Orbit
from shape import reconstruct_shape
from sprites import extract_views
from texture import bake, verify_glb
from upscale import WEIGHTS_SHA256, load_upscaler, upscale_views

HERE = Path(__file__).resolve().parent


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    with TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / path.name
        pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        pending.replace(path)


def check_phase(folder, index, input_count, texture_size):
    report = read_json(folder / "phase.json")
    if report["phase"] != index or report["model_sha256"] != sha256(folder / "model.glb"):
        raise ValueError(f"Unexpected phase or damaged GLB in {folder}")
    for directory in ("views", "views_x4"):
        if len(list((folder / directory).glob("*.png"))) != input_count:
            raise ValueError(f"Missing registered views in {folder / directory}")
    if report["texture_size"] != texture_size:
        raise ValueError(f"Unexpected texture resolution in {folder}")
    return report


def reconstruct_cycle(assets, preset, weights, output, frame_ms, faces, size):
    orbit = Orbit.load(preset)
    if not torch.cuda.is_available():
        raise RuntimeError("The cycle requires CUDA for upscaling and silhouette carving.")
    model = load_upscaler(weights)
    config = {"version": 1, "preset": json.loads(json.dumps(asdict(orbit))),
              "frame_ms": frame_ms, "target_faces": faces, "texture_size": size,
              "weights_sha256": WEIGHTS_SHA256,
              "input_sha256": {name: sha256(assets / name)
                               for name in (orbit.sheet, orbit.palette, orbit.player_palette)}}
    output.mkdir(parents=True, exist_ok=True)
    identity = output / "cycle-input.json"
    if identity.exists():
        if read_json(identity) != config:
            raise ValueError("This directory contains a different cycle. Select another output directory.")
    else:
        with identity.open("x", encoding="utf-8") as stream:
            json.dump(config, stream, indent=2, allow_nan=False)
    phases = output / "phases"
    phases.mkdir(exist_ok=True)
    elevation = None
    reports = []
    for index in range(orbit.frames_per_direction):
        target = phases / f"{index:02}"
        if target.is_dir():
            report = check_phase(target, index, orbit.directions, size)
            print(f"Verified cached phase {index:02}", flush=True)
        else:
            start = time.perf_counter()
            with TemporaryDirectory(dir=phases, prefix=f".build-{index:02}-") as staging:
                folder = Path(staging) / "asset"
                folder.mkdir()
                views, large = folder / "views", folder / "views_x4"
                extract_views(assets, orbit, index, views)
                upscale_views(weights, views, large, orbit.directions, model=model)
                verts, triangles, angle, scores = reconstruct_shape(orbit, views, faces, elevation=elevation)
                bake(orbit, angle, large, verts, triangles, size, folder)
                binary = (folder / "model.glb").read_bytes()
                verify_glb(binary, len(triangles), size)
                report = {"phase": index, "input_views": orbit.directions, "elevation": angle,
                          "held_out_iou": scores[angle], "triangles": len(triangles),
                          "texture_size": size, "model_sha256": hashlib.sha256(binary).hexdigest(),
                          "seconds": round(time.perf_counter() - start, 2)}
                write_json(folder / "phase.json", report)
                folder.rename(target)
            print(f"Phase {index+1:02}/{orbit.frames_per_direction}: {report['seconds']} s, "
                  f"{report['triangles']} triangles, camera {angle} degrees", flush=True)
        if elevation is not None and elevation != report["elevation"]:
            raise ValueError("Inconsistent camera elevation between phases")
        elevation = report["elevation"]
        reports.append(report)
    summary = {"frames": len(reports), "views_per_frame": orbit.directions,
               "source_frames": len(reports) * orbit.directions, "frame_ms": frame_ms,
               "cycle_seconds": len(reports) * frame_ms / 1000, "elevation": elevation,
               "gpu": torch.cuda.get_device_name(), "phases": reports}
    write_json(output / "cycle.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="Resumable cycle directory")
    parser.add_argument("--frame-ms", required=True, type=float, help="Duration of one source phase in ms")
    parser.add_argument("--preset", type=Path, default=HERE / "presets/villager_walk.json")
    parser.add_argument("--weights", type=Path, default=HERE.parents[1] / ".tools/ror_reconstruction/RealESRGAN_x4plus.pth")
    parser.add_argument("--faces", type=int, default=36000)
    parser.add_argument("--texture-size", type=int, default=1024)
    parser.add_argument("--blender", type=Path, help="Render and measure every view, then make the review MP4")
    parser.add_argument("--ffmpeg", default="ffmpeg", help="FFmpeg executable for the review film")
    args = parser.parse_args()
    if args.blender and not args.blender.is_file():
        parser.error(f"Cannot find Blender: {args.blender}")
    if not 0 < args.frame_ms < float("inf") or args.faces < 4 or args.texture_size < 1:
        parser.error("Choose a positive frame duration, a valid triangle budget and a texture size.")
    reconstruct_cycle(args.assets, args.preset, args.weights, args.output, args.frame_ms,
                      args.faces, args.texture_size)
    from pack_cycle import package_cycle

    model, digest = package_cycle(args.output)
    print(model, flush=True)
    if args.blender:
        from film_cycle import make_movie
        from measure_cycle import measure

        rendered = args.output / "rendered"
        if rendered.exists():
            if read_json(rendered / "render.json")["model_sha256"] != digest:
                raise ValueError("Existing renders belong to another GLB. Select a new cycle directory.")
        else:
            subprocess.run([str(args.blender.resolve()), "--background", "--factory-startup", "--threads", "4",
                            "--python-exit-code", "1", "--python", str(HERE / "render_cycle.py"),
                            "--", str(args.output.resolve())], check=True)
        measure(args.output, rendered)
        make_movie(args.output, rendered, args.ffmpeg)


if __name__ == "__main__":
    main()
