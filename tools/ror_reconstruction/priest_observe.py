"""Decode every raw Priest Walk view and save registered 4x colour images."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import time
import zlib

import numpy as np
from PIL import Image
import torch

from orbit import Orbit
from reconstruct_cycle import sha256, write_json
from sprites import extract_views
from upscale import load_upscaler, WEIGHTS_SHA256


HERE = Path(__file__).resolve().parent


def timing(assets, orbit):
    data = zlib.decompress((assets.parent / "Data/empires.dat").read_bytes(), -15)
    key = b"u_all_priest_walkA_<x#>"
    pos = data.index(key, data.index(b"Priest Walk")) + len(key)
    start = data.index(struct.pack("<HHf", orbit.frames_per_direction, orbit.directions, 1.), pos, pos+48)
    dt = struct.unpack_from("<f", data, start+8)[0]
    if abs(dt - 1/75) > 1e-8:
        raise ValueError(f"Check the priest walk timing: {dt}")
    return 1000 / 75


@torch.inference_mode()
def enlarge(net, views, count, folder):
    # Crop transparent margins around each view. Keep the coordinate origin unchanged.
    folder.mkdir()
    for i in range(count):
        name = f"{i:02}.png"
        with Image.open(views/name) as image:
            left, top, right, bottom = image.getbbox()
            x, y = max(0, left-14), max(0, top-14)
            roi = image.crop((x, y, min(image.width, right+14), min(image.height, bottom+14)))
            rgb = torch.from_numpy(np.array(roi.convert("RGB"))).permute(2, 0, 1)[None]
            tensor = rgb.to("cuda", torch.float16, memory_format=torch.channels_last) / 255
            result = net(tensor).clamp(0, 1).mul(255).round().byte()[0].permute(1, 2, 0)
            up = Image.fromarray(result.cpu().numpy())
            up.putalpha(roi.getchannel("A").resize(up.size, Image.Resampling.BILINEAR))
            canvas = Image.new("RGBA", (4*image.width, 4*image.height))
            canvas.paste(up, (4*x, 4*y))
            canvas.save(folder/name, compress_level=2)


def observe(assets, output, weights):
    orbit = Orbit.load(HERE/"presets/priest_walk.json")
    dt = timing(assets, orbit)
    observe_sheet(assets, output, weights, orbit, dt)


def observe_sheet(assets, output, weights, orbit, dt):
    config = {"version": 1, "preset": json.loads(json.dumps(asdict(orbit))), "frame_ms": dt,
              "weights_sha256": WEIGHTS_SHA256, "target_faces": 36000,
              "input_sha256": {file: sha256(assets/file) for file in
                               (orbit.sheet, orbit.palette, orbit.player_palette)}}
    output.mkdir(parents=True, exist_ok=True)
    identity = output/"cycle-input.json"
    if identity.exists() and json.loads(identity.read_bytes()) != config:
        raise ValueError("Cycle input mismatch")
    write_json(identity, config)
    phases = output/"phases"
    phases.mkdir(exist_ok=True)
    net = load_upscaler(weights).half().to(memory_format=torch.channels_last)
    reports = []
    for i in range(orbit.frames_per_direction):
        target = phases/f"{i:02}"
        if not target.exists():
            t = time.perf_counter()
            with TemporaryDirectory(dir=phases) as tmp:
                stage = Path(tmp)/"phase"
                stage.mkdir()
                extract_views(assets, orbit, i, stage/"views")
                enlarge(net, stage/"views", orbit.directions, stage/"views_x4")
                report = {"phase": i, "seconds": round(time.perf_counter()-t, 2)}
                write_json(stage/"phase.json", report)
                stage.rename(target)
        report = json.loads((target/"phase.json").read_bytes())
        if (report["phase"] != i
                or any(len(list((target/d).glob("*.png"))) != orbit.directions for d in ("views", "views_x4"))):
            raise ValueError(f"Incomplete observations: {target}")
        reports.append({"phase": i, "seconds": report["seconds"]})
        print(i, reports[-1], flush=True)
    write_json(output/"raw.json", {"frames": len(reports), "frame_ms": dt,
                                    "gpu": torch.cuda.get_device_name(), "phases": reports})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("assets", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--weights", type=Path, default=HERE.parents[1]/".tools/ror_reconstruction/RealESRGAN_x4plus.pth")
    args = cli.parse_args()
    observe(args.assets, args.output, args.weights)
