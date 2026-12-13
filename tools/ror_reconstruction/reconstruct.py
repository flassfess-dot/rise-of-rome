"""Reconstruct a static textured game object from an orbit of original sprite frames."""
import argparse
from dataclasses import asdict
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from orbit import Orbit

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", required=True, type=Path, help="Local AoE DE Assets directory")
    parser.add_argument("--weights", type=Path, default=HERE.parents[1] / ".tools/ror_reconstruction/RealESRGAN_x4plus.pth",
                        help="Original RealESRGAN_x4plus.pth")
    parser.add_argument("--preset", type=Path, default=HERE / "presets/villager_walk.json")
    parser.add_argument("--phase", type=int, default=0, help="Zero-based frame within each direction")
    parser.add_argument("--faces", type=int, default=36000, help="Target triangle count")
    parser.add_argument("--texture-size", type=int, default=1024, help="Square colour atlas in pixels")
    parser.add_argument("--output", type=Path, default=HERE.parents[1] / "assets/converted/reconstruction",
                        help="Parent for a new run directory")
    parser.add_argument("--blender", type=Path, help="Optional Blender executable for eight renders and IoU")
    args = parser.parse_args()
    orbit = Orbit.load(args.preset)
    if not 0 <= args.phase < orbit.frames_per_direction or args.faces < 4 or args.texture_size < 1:
        parser.error("Check the animation phase, triangle count and texture size.")
    if args.blender and not args.blender.is_file():
        parser.error(f"Cannot find Blender executable: {args.blender}")
    for path in (args.assets / orbit.sheet, args.assets / orbit.palette,
                 args.assets / orbit.player_palette, args.weights):
        if not path.is_file():
            parser.error(f"Missing input: {path}")

    import torch
    import trimesh
    from quality import compare_renders
    from shape import reconstruct_shape
    from sprites import extract_views
    from texture import bake
    from upscale import WEIGHTS_SHA256, upscale_views

    if not torch.cuda.is_available():
        parser.error("Install a CUDA-enabled PyTorch build for the upscaler and silhouette carving.")
    root = args.output.resolve()
    root.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=root, prefix=".build-") as temp:
        output = Path(temp) / "asset"
        output.mkdir()
        views, upscaled = output / "views", output / "views_x4"
        print(f"Extracting {orbit.directions} views at phase {args.phase}", flush=True)
        extract_views(args.assets, orbit, args.phase, views)
        print(f"Upscaling on {torch.cuda.get_device_name()}", flush=True)
        upscale_views(args.weights, views, upscaled, orbit.directions)
        print("Calibrating the camera and reconstructing the visual hull", flush=True)
        verts, faces, elevation, scores = reconstruct_shape(orbit, views, args.faces)
        print(f"Baking the texture at {elevation} degrees of elevation", flush=True)
        bake(orbit, elevation, upscaled, verts, faces, args.texture_size, output)

        # Re-open the serialized GLB, including its material, before publishing the run.
        scene = trimesh.load(BytesIO((output / "model.glb").read_bytes()), file_type="glb",
                             force="scene", process=False)
        mesh, = scene.geometry.values()
        image = getattr(mesh.visual.material, "baseColorTexture", None)
        if (len(mesh.faces) != len(faces) or mesh.visual.uv is None
                or image is None or image.size != (args.texture_size, args.texture_size)):
            raise ValueError("GLB geometry, UVs or embedded colour texture did not round-trip.")
        with (args.assets / orbit.sheet).open("rb") as stream:
            sheet_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        report = {"preset": asdict(orbit), "phase": args.phase, "sheet_sha256": sheet_hash,
                  "weights_sha256": WEIGHTS_SHA256, "gpu": torch.cuda.get_device_name(),
                  "elevation_degrees": elevation, "held_out_iou": scores[elevation],
                  "calibration_iou_by_elevation": scores, "triangles": len(mesh.faces),
                  "texture_size": args.texture_size}
        if args.blender:
            print("Rendering the exported GLB for comparison with the source views", flush=True)
            renders = output / "renders"
            subprocess.run([str(args.blender.resolve()), "--background", "--factory-startup", "--threads", "8",
                            "--python-exit-code", "1", "--python", str(HERE / "render_views.py"), "--",
                            str(output / "model.glb"), str(renders), "0", str(elevation)], check=True)
            report["rendered_silhouettes"] = compare_renders(orbit, upscaled, renders)
        (output / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        run_id = Path(temp).name.removeprefix(".build-")
        target = root / f"{args.preset.stem}-p{args.phase:02}-{run_id}"
        output.rename(target)
    print(target / "model.glb", flush=True)


if __name__ == "__main__":
    main()
