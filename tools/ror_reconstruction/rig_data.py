"""Sample the 45 reconstructed surfaces and their registered 32-view distance fields."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import torch

from orbit import Orbit
from rig_gltf import read_mesh
from shape import carve

PITCH = 1.05   # in source sprite pixels
QUANTIZATION = 0.0001  # metres per stored distance step


def samples(vertices, normals, faces, uv, image, count, seed):
    rng = np.random.default_rng(seed)
    tri = vertices[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    ids = faces[rng.choice(len(faces), size=count, p=area / area.sum())]
    a, b = rng.random((2, count)).astype(np.float32)
    a = np.sqrt(a)
    w = np.stack((1 - a, a * (1 - b), a * b), axis=1)
    pos = (vertices[ids] * w[:, :, None]).sum(axis=1)
    normal = (normals[ids] * w[:, :, None]).sum(axis=1)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
    texcoord = (uv[ids] * w[:, :, None]).sum(axis=1)
    uv_px = np.rint(texcoord * [image.shape[1]-1, image.shape[0]-1]).astype(int)
    rgb = image[uv_px[:, 1].clip(0, image.shape[0]-1), uv_px[:, 0].clip(0, image.shape[1]-1)]
    return pos, normal, rgb, ids, w


def build_data(cycle: Path, cache: Path):
    info = json.loads((cycle / "cycle.json").read_text(encoding="utf-8"))
    cfg = json.loads((cycle / "cycle-input.json").read_text(encoding="utf-8"))["preset"]
    orbit = Orbit(**cfg)
    source_ids = [p["model_sha256"] for p in info["phases"]]
    signature = {"version": 1, "meshes": source_ids, "elevation": info["elevation"], "preset": cfg}
    if cache.exists():
        if json.loads((cache / "source.json").read_text(encoding="utf-8")) != signature:
            raise ValueError(f"Different source animation in cache {cache}")
        return
    cache.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache.parent) as tmp:
        dest = Path(tmp) / "data"
        dest.mkdir()
        points, normals, colors = [], [], []
        fields = None
        for phase in range(info["frames"]):
            folder = cycle / "phases" / f"{phase:02}"
            p, n, c, _, _ = samples(*read_mesh(folder / "model.glb"), 36000, 941+phase)
            points.append(p)
            normals.append(n.astype(np.float16))
            colors.append(c)
            masks = []
            for view in range(orbit.directions):
                with Image.open(folder / "views" / f"{view:02}.png") as im:
                    masks.append(np.asarray(im.getchannel("A")) > 127)
            distances = np.stack([ndi.distance_transform_edt(m) - ndi.distance_transform_edt(~m)
                                  for m in masks]).astype(np.float32)
            volume = carve(orbit, torch.from_numpy(distances).cuda(), info["elevation"], PITCH,
                           range(orbit.directions), tolerate_one=True)
            signed = (ndi.gaussian_filter(volume, 0.65 * 0.95 / PITCH) + 0.05) * orbit.meters_per_pixel
            if fields is None:
                fields = np.lib.format.open_memmap(dest / "fields.npy", mode="w+", dtype=np.int16,
                                                    shape=(info["frames"], *volume.shape))
            fields[phase] = np.rint(np.clip(signed, -0.5, 0.5) / QUANTIZATION).astype(np.int16)
            if phase % 10 == 0:
                print(f"Sampled phase {phase+1}/{info['frames']}", flush=True)
        fields.flush()
        del fields
        np.savez(dest / "surfaces.npz", points=np.stack(points), normals=np.stack(normals),
                 colors=np.stack(colors), field_origin=np.asarray(orbit.volume_min) * orbit.meters_per_pixel,
                 field_pitch=PITCH * orbit.meters_per_pixel)
        (dest / "source.json").write_text(json.dumps(signature), encoding="utf-8")
        dest.rename(cache)
