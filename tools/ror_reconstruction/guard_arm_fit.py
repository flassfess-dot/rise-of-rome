"""Back off the multiview surface fit locally wherever the exported, moving mesh intersects."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from fit_arm_surface import geometric_normals
from refine_arms import neighbors, smooth
from rig_gltf import TO_GLTF, accessor, read_glb, read_mesh, save_glb


def dense_weights(tree, binary):
    attr = tree["meshes"][0]["primitives"][0]["attributes"]
    ids, values = (accessor(tree, binary, attr[k]) for k in ("JOINTS_0", "WEIGHTS_0"))
    full = np.zeros((len(ids), len(tree["skins"][0]["joints"])), np.float64)
    np.add.at(full, (np.arange(len(ids))[:, None], ids), values)
    return full


def guard(target, reference, camera, blender, destination):
    if destination.resolve() in (target.resolve(), reference.resolve()):
        raise ValueError("Choose a separate output GLB")
    tree, data = read_glb(target)
    ref_tree, ref_data = read_glb(reference)
    rest, normals, faces, uv, _ = read_mesh(target)
    ref, _, ref_faces, ref_uv, _ = read_mesh(reference)
    if not (np.array_equal(faces, ref_faces) and np.array_equal(uv, ref_uv) and tree["animations"] == ref_tree["animations"]):
        raise ValueError("The target and clearance reference must share topology, UV and clip")
    vertices, first, inv = np.unique(ref, axis=0, return_index=True, return_inverse=True)
    tri = inv[faces]
    edges = np.unique(np.sort(np.concatenate([tri[:, [0,1]], tri[:, [1,2]], tri[:, [2,0]]]), axis=1), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    both = np.vstack((edges, edges[:, ::-1]))
    length = np.linalg.norm(vertices[both[:, 1]] - vertices[both[:, 0]], axis=1).clip(1e-6)
    graph = coo_matrix((length, both.T), shape=(len(vertices), len(vertices))).tocsr()
    avg = neighbors(vertices, tri)
    avg.data[:] = 1
    avg = diags(1 / np.asarray(avg.sum(axis=1)).ravel()) @ avg
    weights = dense_weights(tree, data)[first]
    ref_weights = dense_weights(ref_tree, ref_data)[first]
    mask = np.zeros(len(first))
    attr = tree["meshes"][0]["primitives"][0]["attributes"]
    destination.parent.mkdir(exist_ok=True, parents=True)
    history = []
    with TemporaryDirectory(dir=destination.parent) as temp:
        temp = Path(temp)
        candidate = temp / "candidate.glb"
        hits_file = temp / "crossings.npz"
        for iteration in range(22):
            p = rest[first].astype(float) + mask[:, None] * (vertices - rest[first])
            if iteration == 0:
                shutil.copyfile(target, candidate)
            else:
                binary = bytearray(data)
                normal = geometric_normals(p, tri)
                for _ in range(2):
                    normal = .65 * normal + .35 * (avg @ normal)
                    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
                influence = smooth(mask[inv, None] / .20)
                normal = normals * (1 - influence) + normal[inv] * influence
                normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
                blended = weights + mask[:, None] * (ref_weights - weights)
                joint = np.argsort(-blended, axis=1, kind="stable")[:, :4]
                skin = np.take_along_axis(blended, joint, axis=1)
                skin[skin < 1e-6] = 0
                skin /= skin.sum(axis=1, keepdims=True)
                joint[skin == 0] = 0
                for key, values in (("POSITION", p[inv] @ TO_GLTF.T), ("NORMAL", normal @ TO_GLTF.T),
                                    ("JOINTS_0", joint[inv]), ("WEIGHTS_0", skin[inv])):
                    array = accessor(tree, binary, attr[key])
                    array[:] = values
                    meta = tree["accessors"][attr[key]]
                    if "min" in meta:
                        meta["min"], meta["max"] = array.min(axis=0).tolist(), array.max(axis=0).tolist()
                save_glb(tree, binary, candidate)
            cmd = [str(blender), "--background", "--factory-startup", "--threads", "4", "--python-exit-code", "1",
                   "--python", str(Path(__file__).with_name("render_arm_check.py")), "--", str(candidate),
                   str(camera.resolve()), str(temp), "--hits", str(hits_file)]
            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(result.stdout.decode(errors="replace")[-2000:])
            with np.load(hits_file) as evidence:
                flagged = evidence["rest"]
                record = {"iteration": iteration, "crossing_vertices": len(flagged),
                          "max_walk_pairs": int(evidence["walk_hits"].max()), "stress_pairs": int(evidence["stress_hits"])}
            history.append(record)
            print(record, flush=True)
            if not len(flagged):
                candidate.replace(destination)
                return history
            dis, seed = cKDTree(p).query(flagged)
            if dis.max() > .00001:
                raise ValueError("Could not register the Blender vertices to the candidate")
            reach = dijkstra(graph, directed=False, indices=np.unique(seed), min_only=True)
            radius = .038 + .006 * max(0, iteration - 8)
            gain = .09 if iteration < 7 else .18
            mask = np.minimum(1, mask + gain * (1 - smooth((reach - .008) / radius)))
    raise RuntimeError("The candidate did not pass the motion intersection test")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("target", type=Path)
    cli.add_argument("reference", type=Path)
    cli.add_argument("camera", type=Path)
    cli.add_argument("blender", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    log = guard(args.target, args.reference, args.camera, args.blender, args.output)
    args.output.with_suffix(".guard.json").write_text(json.dumps(log,indent=2) + "\n", encoding="utf-8")
