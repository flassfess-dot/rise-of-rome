"""Run the registered AoE DE priest walk, from the SLP to the editable model and comparison."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from audit_export import validate
from priest_align import align
from priest_bake import prepare
from priest_clearance import fix
from priest_observe import observe
from priest_refine import refine
from priest_rig import fit as fit_body
from priest_robe import fit as fit_robe
from reconstruct_cycle import sha256

HERE = Path(__file__).resolve().parent


def run(args):
    def blender(script, *argv):
        subprocess.run([str(args.blender), "--background", "--factory-startup", "--threads", "4",
                        "--python-exit-code", "1", "--python", str(HERE/script), "--",
                        *map(str,argv)], check=True)

    cycle, work, final = args.cycle, args.cache, args.output
    if final.exists() or work.exists():
        raise FileExistsError("Use fresh working and output directories. The raw SLP cache can be shared.")
    observe(args.assets, cycle, args.weights)
    align(cycle)
    bake, body, robe, smooth = (work/name for name in ("bake", "body", "robe", "smoothed"))
    prepare(cycle, bake, 10)
    fit_body(cycle, bake, body, 320)
    fit_robe(cycle, bake, body, robe, 400)
    blender("priest_check.py", robe, robe/"geometry.json", "--substeps", 1)
    refine(robe, [robe/"geometry.npy"], smooth)
    fix(smooth, final, args.blender, 16)
    glb = final/"priest-rig.glb"
    issues = validate(glb, args.validator, final/"khronos.json")
    if issues["numErrors"] or issues["numWarnings"]:
        raise ValueError("Check the GLB validation report")
    dense = json.loads((final/"geometry.json").read_bytes())
    if dense["glb_sha256"] != sha256(glb) or dense["samples"] != 640 or dense["samples_with_crossings"]:
        raise ValueError("Review intermediate poses before rendering")
    blender("render_rig.py", cycle, final, "--priest")
    subprocess.run([sys.executable, str(HERE/"review_priest.py"), str(cycle), str(final)], check=True)
    if json.loads((final/"registered.json").read_bytes())["clipped"]:
        raise ValueError("A render touches the image boundary")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", required=True, type=Path)
    cli.add_argument("--cycle", required=True, type=Path)
    cli.add_argument("--cache", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--blender", required=True, type=Path)
    cli.add_argument("--validator", required=True, type=Path)
    cli.add_argument("--weights", type=Path, default=HERE.parents[1]/".tools/ror_reconstruction/RealESRGAN_x4plus.pth")
    run(cli.parse_args())
