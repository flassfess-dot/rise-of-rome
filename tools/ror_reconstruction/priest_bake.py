"""Bake the common priest atlas and signed-distance grids from registered source views."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import torch

from orbit import Orbit
from priest_align import source_file
from reconstruct_cycle import sha256, write_json
from rig_data import PITCH, QUANTIZATION
from shape import carve
from texture import bake, verify_glb


def prepare(cycle, cache, bind):
    folder = cycle/"aligned"
    info = json.loads((folder/"cycle.json").read_bytes())
    orbit = Orbit(**json.loads((cycle/"cycle-input.json").read_bytes())["preset"])
    assert info["raw_manifest_sha256"] == sha256(cycle/"cycle-input.json")
    cache.mkdir(exist_ok=True, parents=True)
    identity = {"bind": bind, "source": sha256(folder/"cycle.json"), "texture_size": 1024}
    if (cache/"identity.json").is_file() and json.loads((cache/"identity.json").read_bytes()) != identity:
        raise ValueError("This cache belongs to another rig")
    with TemporaryDirectory(dir=cache) as tmp:
        stage = Path(tmp)
        bank = stage/"rgb"
        bank.mkdir()
        for d in range(orbit.directions):
            (bank/f"{d:02}.png").write_bytes(source_file(cycle, bind, d, True).read_bytes())
        with np.load(folder/f"{bind:02}.npz") as raw:
            v, tri = raw["v"], raw["f"]
        bake(orbit, info["elevation"], bank, v/orbit.meters_per_pixel, tri, 1024, stage)
        verify_glb((stage/"model.glb").read_bytes(), len(tri), 1024)
        for file in ("model.glb", "base-color.png"):
            (stage/file).replace(cache/file)
        print("Shared texture ready", flush=True)
        fields = None
        for i in range(info["frames"]):
            masks = [np.array(Image.open(source_file(cycle, i, d)).getchannel("A"))>127
                     for d in range(orbit.directions)]
            sdf = np.array([ndi.distance_transform_edt(m)-ndi.distance_transform_edt(~m)
                            for m in masks], np.float32)
            volume = carve(orbit, torch.from_numpy(sdf).cuda(), info["elevation"], PITCH,
                           range(orbit.directions), tolerate_one=True)
            signed = (ndi.gaussian_filter(volume, .65*.95/PITCH)+.05)*orbit.meters_per_pixel
            if fields is None:
                fields = np.lib.format.open_memmap(stage/"fields.npy", "w+", dtype=np.int16,
                                                   shape=(info["frames"], *volume.shape))
            fields[i] = np.rint(signed.clip(-.5, .5)/QUANTIZATION).astype(np.int16)
            if i%10 == 0:
                print(i, "distance field", volume.shape, flush=True)
        fields.flush()
        del fields
        (stage/"fields.npy").replace(cache/"fields.npy")
        write_json(cache/"identity.json", identity)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cycle", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--bind", type=int, default=10)
    args = cli.parse_args()
    prepare(args.cycle, args.cache, args.bind)
