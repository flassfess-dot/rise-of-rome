"""Rebuild and verify the villager's axillae from the existing rig and calibrated game cameras."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from fit_arm_surface import fit
from guard_arm_fit import guard
from rebake_arms import bake
from refine_arms import refine

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(cycle, original, cache, blender, output, wall_fit, review=False, validator=None, ffmpeg="ffmpeg"):
    source = original / "villager-rig.glb"
    control = original / "rendered" / "render.json"
    ident = {"version": 1, "source_sha256": digest(source), "camera_sha256": digest(control),
             "cycle_sha256": digest(cycle / "cycle-input.json"), "wall_fit": wall_fit,
             "shoulder_drop_fraction": .46, "fold_radius_m": .030, "narrow": .20}
    model = output / "villager-rig.glb"
    if output.exists():
        manifest = json.loads((output / "arms.json").read_bytes())
        if manifest["inputs"] != ident or manifest["glb_sha256"] != digest(model):
            raise ValueError("This output belongs to a different rig or fit")
    else:
        output.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=output.parent, prefix=".arms-") as work:
            tmp = Path(work)
            stage = tmp / "finish"
            stage.mkdir()
            clearance = tmp / "clearance.glb"
            sculpt, fitted, corrected = (tmp / name for name in ("shape.glb", "fit.glb", "corrected.glb"))
            refine(source, clearance, .34, 0, .048, clearance_reference=True)
            refine(source, sculpt, .46, .20, .030)
            offsets = fit(cycle, cache, source, sculpt, fitted, wall_fit)
            history = guard(fitted, clearance, control, blender, corrected)
            texels = bake(cycle, corrected, stage / model.name)
            manifest = {"inputs": ident, "glb_sha256": digest(stage / model.name), "local_texels": texels,
                        "offset_quantiles_m": offsets, "intersection_corrections": history}
            (stage / "arms.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            stage.rename(output)
    if validator:
        subprocess.run([sys.executable, str(HERE / "audit_export.py"), str(model), str(output / "khronos.json"),
                        "--validator", str(validator)], check=True)
    if review:
        def in_blender(script, *args):
            subprocess.run([str(blender), "--background", "--factory-startup", "--threads", "4", "--python-exit-code",
                            "1", "--python", str(HERE / script), "--", *map(str, args)], check=True)
        def python(script, *args):
            subprocess.run([sys.executable, str(HERE / script), *map(str, args)], check=True)
        if not (output / "rendered").exists():
            in_blender("render_rig.py", cycle, output)
        final_camera = output / "rendered" / "render.json"
        if json.loads(final_camera.read_bytes())["model_sha256"] != digest(model):
            raise ValueError("The rendered views belong to a different export")
        for path, folder in ((source, "before-test"), (model, "after-test")):
            in_blender("render_arm_check.py", path, control, output / folder, "--sweep")
        in_blender("audit_mesh.py", output, output / "geometry.json")
        python("audit_arm_clearance.py", cycle, original, output, output / "arm-clearance.json",
               "--motion", output / "after-test" / "upper-geometry.json")
        python("review_arm_clearance.py", cycle, original, output, output / "before-test", output / "after-test",
               "--ffmpeg", ffmpeg)
    print(model, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cycle", type=Path)
    cli.add_argument("original", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--blender", type=Path, required=True)
    cli.add_argument("--cache", type=Path, default=HERE.parents[1] / ".tools/ror_reconstruction/rig-observations")
    cli.add_argument("--wall-fit", type=float, default=.50)
    cli.add_argument("--review", action="store_true")
    cli.add_argument("--validator", type=Path)
    cli.add_argument("--ffmpeg", default="ffmpeg")
    args = cli.parse_args()
    build(args.cycle.resolve(), args.original.resolve(), args.cache.resolve(), args.blender.resolve(),
          args.output.resolve(), args.wall_fit, args.review, args.validator, args.ffmpeg)
