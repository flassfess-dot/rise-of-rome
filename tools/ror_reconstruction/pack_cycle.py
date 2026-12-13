"""Package textured phase meshes into a standard glTF STEP animation, in source time."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh


def pack_cycle(folder, frame_seconds, count, destination):
    if count < 2 or not np.isfinite(frame_seconds) or frame_seconds <= 0:
        raise ValueError("A cycle needs at least two phases and a positive frame duration")
    scene = trimesh.Scene()
    for i in range(count):
        name = f"phase_{i:02}"
        src = trimesh.load(folder / f"{i:02}" / "model.glb", file_type="glb",
                           force="scene", process=False)
        mesh, = src.geometry.values()
        if mesh.visual.uv is None or getattr(mesh.visual.material, "baseColorTexture", None) is None:
            raise ValueError(f"{name} has no embedded colour texture")
        scene.add_geometry(mesh, node_name=name, geom_name=name)

    def animate(buffers, tree):
        def accessor(name, values, kind, extrema=False):
            index = len(tree["accessors"])
            item = {"bufferView": len(buffers), "componentType": 5126,
                    "count": len(values), "type": kind}
            if extrema:
                item.update(min=[float(values[0])], max=[float(values[-1])])
            buffers[name] = values.astype("<f4").tobytes()
            tree["accessors"][name] = item
            return index

        times = np.arange(count + 1, dtype=np.float32) * np.float32(frame_seconds)
        timeline = accessor("walk_times", times, "SCALAR", extrema=True)
        nodes = {node.get("name"): index for index, node in enumerate(tree["nodes"])}
        clip = {"name": "Walk", "channels": [], "samplers": []}
        for phase in range(count):
            index = nodes[f"phase_{phase:02}"]
            scale = np.zeros((count + 1, 3), dtype=np.float32)
            scale[phase] = 1
            scale[-1] = scale[0]
            node = tree["nodes"][index]
            node.pop("matrix", None)  # Our phase nodes have identity transforms.
            node["scale"] = scale[0].tolist()
            output = accessor(f"walk_scale_{phase:02}", scale, "VEC3")
            clip["samplers"].append({"input": timeline, "output": output, "interpolation": "STEP"})
            clip["channels"].append({"sampler": phase, "target": {"node": index, "path": "scale"}})
        tree["animations"] = [clip]

    data = trimesh.exchange.gltf.export_glb(scene, include_normals=True, buffer_postprocessor=animate)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        result = Path(tmp) / destination.name
        result.write_bytes(data)
        result.replace(destination)


def package_cycle(cycle):
    info = json.loads((cycle / "cycle.json").read_text(encoding="utf-8"))
    signature = {"phase_sha256": [item["model_sha256"] for item in info["phases"]],
                 "frame_ms": info["frame_ms"]}
    output = cycle / "walk.glb"
    record = cycle / "walk-package.json"

    def binary_hash():
        with output.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    if record.is_file() and output.is_file():
        previous = json.loads(record.read_text(encoding="utf-8"))
        if previous.get("source") == signature and previous.get("glb_sha256") == binary_hash():
            return output, previous["glb_sha256"]
    pack_cycle(cycle / "phases", info["frame_ms"] / 1000, info["frames"], output)
    digest = binary_hash()
    with TemporaryDirectory(dir=cycle) as tmp:
        pending = Path(tmp) / record.name
        pending.write_text(json.dumps({"source": signature, "glb_sha256": digest}, indent=2)
                           + "\n", encoding="utf-8")
        pending.replace(record)
    return output, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cycle", type=Path)
    args = parser.parse_args()
    output, _ = package_cycle(args.cycle)
    print(output)


if __name__ == "__main__":
    main()
