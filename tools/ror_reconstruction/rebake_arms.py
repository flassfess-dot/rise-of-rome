"""Reproject the game's skin colour onto the reshaped upper body across the walk."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy import ndimage
import torch
from torch.nn import functional as F

from orbit import Orbit
from refine_arms import smooth
from rig_gltf import accessor, read_glb, read_mesh
from rig_texture import replace_image
from rig_weights import joint_frames
from texture import atlas_lookup


@torch.inference_mode()
def bake(cycle, model, destination):
    if model.resolve() == destination.resolve():
        raise ValueError("Choose a separate output GLB")
    setup = json.loads((cycle / "cycle-input.json").read_text(encoding="utf-8"))["preset"]
    orbit = Orbit(**setup)
    elevation = json.loads((cycle / "cycle.json").read_text(encoding="utf-8"))["elevation"]
    tree, binary = read_glb(model)
    attr = tree["meshes"][0]["primitives"][0]["attributes"]
    rotations, offsets = joint_frames(tree, binary)
    vertices, _, faces, uv, image = read_mesh(model)
    points, first, inv = np.unique(vertices, axis=0, return_index=True, return_inverse=True)
    tex_uv = uv.copy()
    tex_uv[:, 1] = 1 - tex_uv[:, 1]
    y, x, tri, bary = atlas_lookup(tex_uv, faces, image.shape[0])
    at = (vertices[tri] * bary[:, :, None]).sum(axis=1)
    height = at[:, 2]
    strength = smooth((height - .965) / .105) * (1 - smooth((height - 1.409) / .105))
    old_rgb = image[y, x].astype(float)
    strength *= smooth((old_rgb[:, 0] - old_rgb[:, 2] + 8) / 22)
    valid = np.zeros(image.shape[:2], dtype=bool)
    valid[y, x] = True
    keep = strength > .001
    y, x, tri, bary, strength = y[keep], x[keep], tri[keep], bary[keep], strength[keep]
    def gpu(value, dtype=torch.float32):
        return torch.as_tensor(np.asarray(value), device="cuda", dtype=dtype)
    pts, faces_gpu = gpu(points), gpu(inv[faces], torch.long)
    tex_tri, bary = gpu(inv[tri], torch.long), gpu(bary[:, :, None])
    ids = gpu(accessor(tree, binary, attr["JOINTS_0"])[first], torch.long)
    weights = gpu(accessor(tree, binary, attr["WEIGHTS_0"])[first])
    bases = [gpu(orbit.basis(i, elevation)) for i in range(orbit.directions)]
    anchor = gpu(orbit.anchor)
    size = orbit.canvas_size
    estimates, confidences = [], []
    for phase, (r, t) in enumerate(zip(rotations, offsets)):
        r, t = gpu(r), gpu(t)
        each = (r[ids] @ pts[:, None, :, None]).squeeze(-1) + t[ids]
        moved = (each * weights[:, :, None]).sum(dim=1)
        three = moved[faces_gpu]
        area = torch.cross(three[:, 1] - three[:, 0], three[:, 2] - three[:, 0], dim=1)
        normal = torch.zeros_like(moved)
        for corner in range(3):
            normal.index_add_(0, faces_gpu[:, corner], area)
        normals = F.normalize((F.normalize(normal, dim=1)[tex_tri] * bary).sum(dim=1), dim=1)
        surface = (moved[tex_tri] * bary).sum(dim=1) / orbit.meters_per_pixel
        # The revised mesh itself determines which inner-arm and sidewall samples are visible.
        occluders = torch.cat((moved, three.mean(dim=1)), dim=0) / orbit.meters_per_pixel
        total = torch.zeros(len(surface), device="cuda")
        color = torch.zeros_like(surface)
        for i, basis in enumerate(bases):
            screen = surface @ basis.T
            geometry = occluders @ basis.T
            all_samples = torch.cat((screen, geometry), dim=0)
            ij = (all_samples[:, :2] + anchor).round().long().clamp(0, size - 1)
            depth = torch.full((size * size,), -1e4, device="cuda")
            depth.scatter_reduce_(0, ij[:, 1] * size + ij[:, 0], all_samples[:, 2], reduce="amax")
            near = F.max_pool2d(depth.reshape(1, 1, size, size), 3, 1, 1)[0, 0]
            idx = ij[:len(surface)]
            visible = torch.exp(-((near[idx[:, 1], idx[:, 0]] - screen[:, 2] - 1.8).clamp(0, 40)))
            grid = ((screen[:, :2] + anchor + .5) * (2 / size) - 1).reshape(1, 1, -1, 2)
            with Image.open(cycle / "phases" / f"{phase:02}" / "views_x4" / f"{i:02}.png") as im:
                source = gpu(np.asarray(im, dtype=np.float32)).permute(2, 0, 1)[None]
            rgba = F.grid_sample(source, grid, padding_mode="zeros", align_corners=False)[0, :, 0].T
            skin = ((rgba[:, 0] - rgba[:, 2] + 3) / 14).clamp(0, 1)
            alpha = ((rgba[:, 3] - 238) / 17).clamp(0, 1)
            weight = (normals @ basis[2]).clamp_min(0).pow(10) * visible * skin * alpha
            total += weight
            color += rgba[:, :3] * weight[:, None]
        estimates.append((color / total.clamp_min(1e-8)[:, None]).clamp(0, 255).round().byte().cpu().numpy())
        confidences.append(total.clamp(0, 4).half().cpu().numpy())
        if phase % 10 == 0:
            print(f"Projected {phase + 1}/{len(rotations)} poses", flush=True)
    colors, confidence = np.stack(estimates), np.stack(confidences)
    result = image.copy()
    for start in range(0, len(x), 12288):
        s = slice(start, start + 12288)
        old = image[y[s], x[s]].astype(np.float32)
        obs = colors[:, s].astype(np.float32)
        conf = np.minimum(1, confidence[:, s].astype(np.float32) / .55)
        # Exclude occluded views before computing the robust temporal colour estimate.
        masked = np.ma.array(obs, mask=np.broadcast_to((conf < .045)[:, :, None], obs.shape))
        median = np.ma.median(masked, axis=0).filled(0)
        error = np.mean((obs - median[None]) ** 2, axis=2)
        weight = conf / (1 + error / (16 ** 2)) ** 2
        support = weight.sum(axis=0)
        average = (obs * weight[:, :, None]).sum(axis=0) / support.clip(1e-6)[:, None]
        mix = (.98 * strength[s] * np.minimum(1, support / (len(rotations) * .17)))[:, None]
        result[y[s], x[s]] = np.rint(old + mix * (average - old)).clip(0, 255).astype(np.uint8)
    distance, nearest = ndimage.distance_transform_edt(~valid, return_indices=True)
    margin = (distance > 0) & (distance <= 9)
    result[margin] = result[nearest[0][margin], nearest[1][margin]]
    destination.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "rig.glb"
        replace_image(model, staged, Image.fromarray(result))
        staged.replace(destination)
    return len(x)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cycle", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    print("Upper body texels", bake(args.cycle, args.model, args.output))
