"""Fit the closed skin surface to the game's multi-pose silhouette fields while retaining both axillary gaps."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import ndimage
from scipy.sparse import diags

from refine_arms import fit_folds, neighbors, plane_distance, smooth
from rig_data import QUANTIZATION
from rig_gltf import TO_GLTF, accessor, read_glb, read_mesh, save_glb
from rig_weights import joint_frames


def geometric_normals(points, faces):
    area = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
    normal = np.zeros_like(points)
    for k in range(3):
        np.add.at(normal, faces[:, k], area)
    return normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)


def fit(cycle, cache, source, model, destination, wall_fit=1.):
    if destination.resolve() in (source.resolve(), model.resolve()):
        raise ValueError("Choose a separate output GLB")
    source_manifest = json.loads((cache / "source.json").read_bytes())
    cycle_manifest = json.loads((cycle / "cycle.json").read_bytes())
    if source_manifest["meshes"] != [p["model_sha256"] for p in cycle_manifest["phases"]]:
        raise ValueError("Cached silhouette fields belong to another animation")
    ref_v, _, ref_f, _, _ = read_mesh(source)
    base_tree, base_binary = read_glb(source)
    folds = fit_folds(ref_v, ref_f, base_tree, base_binary, .34)
    tree, data = read_glb(model)
    binary = bytearray(data)
    vertices, original_normals, faces, _, _ = read_mesh(model)
    v, first, inv = np.unique(vertices, axis=0, return_index=True, return_inverse=True)
    v = v.astype(np.float64)
    tri = inv[faces]
    attr = tree["meshes"][0]["primitives"][0]["attributes"]
    ids = accessor(tree, binary, attr["JOINTS_0"])[first]
    weights = accessor(tree, binary, attr["WEIGHTS_0"])[first]
    normal = geometric_normals(v, tri)
    graph = neighbors(v, tri)
    graph.data[:] = 1
    avg = diags(1 / np.asarray(graph.sum(axis=1)).ravel()) @ graph
    for _ in range(3):
        normal = .65 * normal + .35 * (avg @ normal)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    envelope = smooth((v[:, 2] - .986) / .084) * (1 - smooth((v[:, 2] - 1.405) / .085))
    fields = np.load(cache / "fields.npy", mmap_mode="r")
    with np.load(cache / "surfaces.npz") as metadata:
        pitch, origin = float(metadata["field_pitch"]), metadata["field_origin"]
    r, t = joint_frames(tree, binary)
    idx = np.flatnonzero(envelope > .001)
    estimates, confidences = [], []
    for frame in range(len(r)):
        rotations = r[frame][ids[idx]]
        moved = ((np.einsum("vkij,vj->vki", rotations, v[idx]) + t[frame][ids[idx]]) * weights[idx, :, None]).sum(1)
        direction = (np.einsum("vkij,vj->vki", rotations, normal[idx]) * weights[idx, :, None]).sum(1)
        center, step = (moved - origin) / pitch, .005 * direction / pitch
        def at(coords):
            return ndimage.map_coordinates(fields[frame], coords.T, order=1, mode="nearest",
                                          output=np.float32) * QUANTIZATION
        distance = at(center)
        gradient = (at(center + step) - at(center - step)) / .010
        conf = np.clip((-gradient - .18) / .7, 0, 1)
        estimate = np.clip(distance / np.maximum(-gradient, .25), -.035, .045)
        estimates.append(estimate)
        confidences.append(conf)
    displacement, confidence = np.stack(estimates), np.stack(confidences)
    value = np.zeros(len(idx))
    for _ in range(4):
        robust = confidence / (1 + ((displacement - value[None]) / .012) ** 2)
        value = (robust * displacement).sum(axis=0) / robust.sum(axis=0).clip(1e-9)
    target = np.zeros(len(v))
    target[idx] = value * np.clip(confidence.mean(axis=0) / .35, 0, 1)
    delta = target.copy()
    for _ in range(28):
        delta = .08 * target + .92 * (avg @ delta)
    delta *= envelope
    # Retain clearance between opposing surfaces when the silhouette hull cannot see between them.
    for fold in folds:
        d = plane_distance(v, fold)
        toward = -np.sign(d) * (normal[:, :2] @ fold["axis"])
        bank = smooth((toward - .12) / .62) * (1 - smooth((np.abs(d) - .047) / .060))
        bank *= smooth((v[:, 2] - .99) / .11) * (1 - smooth((v[:, 2] - fold["target"]) / .055))
        delta -= np.maximum(delta, 0) * bank * (1 - wall_fit)
        guard = (toward > .22) & (v[:, 2] < fold["target"] + .015)
        limit = np.maximum(0, np.abs(d[guard]) - .004) / toward[guard]
        delta[guard] = np.minimum(delta[guard], limit)
    new = v + normal * delta[:, None]
    updated = geometric_normals(new, tri)
    for _ in range(2):
        updated = .65 * updated + .35 * (avg @ updated)
        updated /= np.maximum(np.linalg.norm(updated, axis=1, keepdims=True), 1e-12)
    blend = envelope[inv, None]
    normals = updated[inv] * blend + original_normals * (1 - blend)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    for key, values in (("POSITION", new[inv]), ("NORMAL", normals)):
        array = accessor(tree, binary, attr[key])
        array[:] = values @ TO_GLTF.T
        meta = tree["accessors"][attr[key]]
        if "min" in meta:
            meta["min"], meta["max"] = array.min(axis=0).tolist(), array.max(axis=0).tolist()
    destination.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        tmp_file = Path(tmp) / "rig.glb"
        save_glb(tree, binary, tmp_file)
        tmp_file.replace(destination)
    return np.quantile(delta[idx], [.05, .5, .95]).tolist()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cycle", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("source", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--wall-fit", type=float, default=1.)
    args = cli.parse_args()
    print("Surface offset quantiles, metres", fit(args.cycle, args.cache, args.source, args.model, args.output, args.wall_fit))
