"""Run Khronos glTF Validator and optionally normalize a separate copy of the pilot rig."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from rig_gltf import accessor, read_glb, save_glb


RUN_VALIDATOR = """
const fs = require('node:fs');
const [modulePath, input, output] = process.argv.slice(1);
const validator = require(modulePath);
validator.validateBytes(new Uint8Array(fs.readFileSync(input)), {
  uri: require('node:path').basename(input), maxIssues: 0
}).then(report => fs.writeFileSync(output, JSON.stringify(report, null, 2)))
  .catch(error => { console.error(error); process.exitCode = 1; });
"""


def validate(source, module, output):
    output.parent.mkdir(exist_ok=True, parents=True)
    subprocess.run(["node", "-e", RUN_VALIDATOR, str(module.resolve()), str(source.resolve()),
                    str(output.resolve())], check=True)
    issues = json.loads(output.read_text(encoding="utf-8"))["issues"]
    print(f"{source.name}: {issues['numErrors']} errors, {issues['numWarnings']} warnings, "
          f"{issues['numInfos']} infos, {issues['numHints']} hints.")
    print(dict(Counter(m["code"] for m in issues["messages"])))
    return issues


def normalize(source, destination):
    tree, data = read_glb(source)
    binary = bytearray(data)
    scene, = tree["scenes"]
    mesh, = tree["meshes"]
    primitive, = mesh["primitives"]
    attrs = primitive["attributes"]
    weights = accessor(tree, binary, attrs["WEIGHTS_0"])
    joints = accessor(tree, binary, attrs["JOINTS_0"])
    joints[weights == 0] = 0
    for index in attrs.values():
        tree["bufferViews"][tree["accessors"][index]["bufferView"]]["target"] = 34962
    tree["bufferViews"][tree["accessors"][primitive["indices"]]["bufferView"]]["target"] = 34963
    mesh_id, = [i for i, n in enumerate(tree["nodes"]) if n.get("mesh") == 0 and n.get("skin") == 0]
    if mesh_id not in scene["nodes"]:
        parent_id, = [i for i, n in enumerate(tree["nodes"]) if mesh_id in n.get("children", [])]
        parent = tree["nodes"][parent_id]
        animated = {ch["target"].get("node") for clip in tree["animations"] for ch in clip["channels"]}
        if parent_id not in scene["nodes"] or set(parent) - {"name", "children"} or parent_id in animated:
            raise ValueError("This repair requires the untransformed, unanimated scene root of the pilot")
        parent["children"].remove(mesh_id)
        scene["nodes"].append(mesh_id)
    save_glb(tree, binary, destination)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("report", type=Path)
    cli.add_argument("--validator", type=Path, required=True, help="Installed gltf-validator package directory")
    cli.add_argument("--clean-copy", type=Path, help="Write a separately validated GLB")
    args = cli.parse_args()
    paths = [args.source, args.report]
    if args.clean_copy:
        paths.extend([args.clean_copy, args.clean_copy.with_suffix(".khronos.json")])
    if len({p.resolve() for p in paths}) < len(paths):
        cli.error("Choose distinct paths for the source, reports and normalized copy")
    initial = validate(args.source, args.validator, args.report)
    if initial["numErrors"]:
        return 1
    if args.clean_copy:
        dest = args.clean_copy
        dest.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            candidate = Path(tmp) / dest.name
            normalize(args.source, candidate)
            final = validate(candidate, args.validator, dest.with_suffix(".khronos.json"))
            if final["numErrors"] or final["numWarnings"]:
                return 1
            candidate.replace(dest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
