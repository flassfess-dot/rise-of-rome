"""Raise the axillary fold of the skinned villager using horizontal sections of the bind mesh."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from audit_export import normalize
from rig_gltf import TO_GLTF, accessor, read_glb, read_mesh, save_glb


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def sections(points, faces, z):
    """Polylines as point sets, joining intersections through welded mesh edges."""
    heights = points[faces, 2]
    selected = (heights.min(axis=1) <= z) & (heights.max(axis=1) > z)
    tri = faces[selected]
    if not len(tri):
        return []
    following = np.roll(tri, -1, axis=1)
    hit = (points[tri, 2] > z) != (points[following, 2] > z)
    pairs = np.sort(np.column_stack((tri[hit], following[hit])), axis=1)
    edges, inverse = np.unique(pairs, axis=0, return_inverse=True)
    links = inverse.reshape(-1, 2)
    graph = coo_matrix((np.ones(len(links)), links.T), shape=(len(edges), len(edges)))
    count, group = connected_components(graph, directed=False)
    a, b = points[edges[:, 0]], points[edges[:, 1]]
    fraction = (z - a[:, 2]) / (b[:, 2] - a[:, 2])
    xy = a[:, :2] + fraction[:, None] * (b[:, :2] - a[:, :2])
    return sorted([xy[group == i] for i in range(count) if (group == i).sum() > 5],
                  key=lambda p: -np.prod(np.ptp(p, axis=0)))


def arm_loop(loops, sign):
    if not loops:
        return None
    trunk = loops[0]
    for part in loops[1:]:
        if (part[:, 0].mean() - trunk[:, 0].mean()) * sign > .08:
            return part
    return None


def weld(vertices, faces):
    points, inverse = np.unique(vertices, axis=0, return_inverse=True)
    return points, inverse[faces]


def bind_landmarks(tree, binary):
    nodes = tree["skins"][0]["joints"]
    names = [tree["nodes"][j]["name"] for j in nodes]
    inverse = accessor(tree, binary, tree["skins"][0]["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    return names, np.linalg.inv(inverse)[:, :3, 3] @ TO_GLTF


def fit_folds(vertices, faces, tree, binary, drop):
    vertices, faces = weld(vertices, faces)
    names, joints = bind_landmarks(tree, binary)
    folds = []
    for side, sign in (("L", 1), ("R", -1)):
        shoulder = joints[names.index("UpperArm." + side)]
        elbow = joints[names.index("Forearm." + side)]
        lo, hi = float(elbow[2] - .05), float(shoulder[2])
        for _ in range(10):
            mid = (lo + hi) / 2
            if arm_loop(sections(vertices, faces, mid), sign) is None:
                hi = mid
            else:
                lo = mid
        loops = sections(vertices, faces, lo - .012)
        arm = arm_loop(loops, sign)
        if arm is None:
            raise ValueError(f"No separate {side} arm near the elbow")
        trunk = loops[0]
        distances, indices = cKDTree(trunk).query(arm)
        i = distances.argmin()
        midpoint = (arm[i] + trunk[indices[i]]) / 2
        angles = np.radians(np.arange(-65, 66))
        axes = np.stack((sign * np.cos(angles), np.sin(angles)), axis=1)
        gaps = (arm @ axes.T).min(axis=0) - (trunk @ axes.T).max(axis=0)
        axis = axes[gaps.argmax()]
        target = float(shoulder[2] - drop * np.linalg.norm(shoulder - elbow))
        folds.append(dict(side=side, axis=axis, center=midpoint, base=lo, target=target,
                          shoulder=shoulder, elbow=elbow))
    return folds


def plane_distance(points, fold):
    return (points[:, :2] - fold["center"]) @ fold["axis"]


def reshape(points, folds):
    new = points.astype(np.float64).copy()
    for fold in folds:
        z = points[:, 2]
        base, target = fold["base"], fold["target"]
        height = target - base
        if height <= 0:
            continue
        shoulder_z = fold["shoulder"][2]
        d = plane_distance(points, fold)
        across = np.exp(-.5 * (d / fold["radius"]) ** 2)
        up = smooth((z - (base - .13)) / .115)
        down = 1 - smooth((z - base) / (shoulder_z + .095 - base))
        influence = up * down * across
        new[:, 2] += height * influence
        # Fill the opposing banks towards the dividing plane without crossing it.
        # These surfaces can overlap in projection even though the limbs are mobile.
        active = smooth((new[:, 2] - 1.005) / .102) * (1 - smooth((new[:, 2] - 1.275) / .125))
        inward = -fold["narrow"] * d * np.exp(-.5 * (d / .063) ** 2) * active
        if fold["clearance_reference"]:
            inward = influence * .010 * np.tanh(d / .015)
        new[:, :2] += inward[:, None] * fold["axis"]
    return new


def neighbors(vertices, faces):
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    both = np.vstack((edges, edges[:, ::-1]))
    distance = np.linalg.norm(vertices[both[:, 1]] - vertices[both[:, 0]], axis=1)
    return coo_matrix((1 / np.maximum(distance, .0005), both.T),
                      shape=(len(vertices), len(vertices))).tocsr()


def fair_surface(rest, moved, normals, faces, folds):
    _, first, inverse = np.unique(rest, axis=0, return_index=True, return_inverse=True)
    pos, tri = moved[first].copy(), inverse[faces]
    graph = neighbors(pos, tri)
    graph.data[:] = 1
    avg = diags(1 / np.asarray(graph.sum(axis=1)).ravel()) @ graph
    amount = np.zeros(len(pos))
    for fold in folds:
        d = np.abs(plane_distance(rest[first], fold))
        vertical = smooth((pos[:, 2] - 1.01) / .09) * (1 - smooth((pos[:, 2] - 1.36) / .09))
        amount = np.maximum(amount, vertical * (1 - smooth((d - .055) / .060)))
    for _ in range(25):
        for rate in (.58, -.28):
            pos += rate * amount[:, None] * (avg @ pos - pos)
    area = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    normal = np.zeros_like(pos)
    for k in range(3):
        np.add.at(normal, tri[:, k], area)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    for _ in range(2):
        normal = .65 * normal + .35 * (avg @ normal)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    result = normals * (1 - amount[inverse, None]) + normal[inverse] * amount[inverse, None]
    result /= np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1e-12)
    return pos[inverse], result


def arm_influence(vertices, graph, fold):
    below = vertices[:, 2] < fold["target"] - .060
    idx = np.flatnonzero(below)
    count, group = connected_components(graph[idx][:, idx], directed=False)
    sign = 1 if fold["side"] == "L" else -1
    islands = [idx[group == i] for i in range(count) if (group == i).sum() > 100]
    if len(islands) != 3:
        raise ValueError("The arms must be separate from the trunk below the repaired axillae")
    bank = max(islands, key=lambda a: sign * vertices[a, 0].mean())
    d, z = plane_distance(vertices, fold), vertices[:, 2]
    shoulder = fold["shoulder"][2]
    value = np.zeros(len(vertices))
    value[bank] = 1
    high_arm = (d > .072) & (z < shoulder + .025) & ~below
    value[high_arm] = 1
    fixed = below | high_arm | (d < -.084) | (z > shoulder + .09)
    free = ~fixed
    prior = smooth((d + .050) / .100) * (1 - smooth((z - shoulder - .010) / .08))
    degree = np.asarray(graph.sum(axis=1)).ravel()
    stiffness = .020
    matrix = diags(degree * (1 + stiffness)) - graph
    rhs = graph[free][:, fixed] @ value[fixed] + (degree * stiffness * prior)[free]
    value[free] = spsolve(matrix[free][:, free], rhs)
    distance, nearby = cKDTree(vertices).query(vertices, k=72)
    spatial = np.exp(-.5 * (distance / .023) ** 2)
    blurred = (spatial * value[nearby]).sum(axis=1) / spatial.sum(axis=1)
    mix = smooth((z - fold["target"] + .053) / .070)
    return (value + mix * (blurred - value)).clip(0, 1)


def skin_weights(pos, faces, folds, names, ids, weights):
    v, first, inverse = np.unique(pos, axis=0, return_index=True, return_inverse=True)
    graph = neighbors(v, inverse[faces])
    full = np.zeros((len(v), len(names)), dtype=np.float64)
    np.add.at(full, (np.arange(len(v))[:, None], ids[first]), weights[first])
    result = np.zeros_like(full)
    arm_groups = []
    for fold in folds:
        group = [names.index(b + "." + fold["side"]) for b in ("UpperArm", "Forearm", "Hand")]
        arm_groups.extend(group)
        mass = arm_influence(v, graph, fold)
        inside = full[:, group].copy()
        inside[:, 0] += 1e-7
        inside /= inside.sum(axis=1, keepdims=True)
        upper = smooth((v[:, 2] - fold["elbow"][2] - .015) / .090)
        inside *= 1 - upper[:, None]
        inside[:, 0] += upper
        result[:, group] = inside * mass[:, None]
    core = full.copy()
    core[:, arm_groups] = 0
    core[:, names.index("Chest")] += .001
    core /= core.sum(axis=1, keepdims=True)
    # Interpolate the ribcage through spine, chest and the ipsilateral clavicle.
    # A spatially coherent trunk prevents a single thin triangle inheriting a different joint mix.
    z = v[:, 2]
    torso = np.zeros_like(core)
    chest = smooth((z - 1.075) / .230)
    hips = .40 * (1 - smooth((z - .99) / .165))
    torso[:, names.index("Hips")] = hips
    torso[:, names.index("Spine")] = (1 - hips) * (1 - chest)
    torso[:, names.index("Chest")] = (1 - hips) * chest
    for fold in folds:
        lateral = smooth((plane_distance(v, fold) + .105) / .135)
        amount = .42 * lateral * smooth((z - 1.215) / .17)
        torso[:, names.index("Clavicle." + fold["side"])] = amount
        torso[:, names.index("Chest")] -= amount
    torso = torso.clip(0)
    torso /= torso.sum(axis=1, keepdims=True)
    mask = smooth((z - 1.07) / .095) * (1 - smooth((z - 1.41) / .07))
    core += mask[:, None] * (torso - core)
    result += core * np.maximum(0, 1 - result.sum(axis=1, keepdims=True))
    strength = smooth((v[:, 2] - .970) / .100) * (1 - smooth((v[:, 2] - 1.45) / .07))
    blended = full * (1 - strength[:, None]) + result * strength[:, None]
    selected = np.argsort(-blended, axis=1, kind="stable")[:, :4]
    new_weights = np.take_along_axis(blended, selected, axis=1)
    new_weights[new_weights < 1e-6] = 0
    new_weights /= new_weights.sum(axis=1, keepdims=True)
    selected[new_weights == 0] = 0
    return selected[inverse], new_weights[inverse]


def moved_normals(vertices, normals, folds):
    eps = 1e-5
    basis = np.eye(3) * eps
    jac = np.stack([(reshape(vertices + d, folds) - reshape(vertices - d, folds)) / (2 * eps)
                    for d in basis], axis=2)
    normal = np.linalg.solve(jac.transpose(0, 2, 1), normals[:, :, None]).squeeze(2)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    return normal, float(np.linalg.det(jac).min())


def refine(source, destination, drop, narrow, radius=.048, clearance_reference=False):
    if source.resolve() == destination.resolve():
        raise ValueError("Choose a separate output GLB")
    tree, data = read_glb(source)
    binary = bytearray(data)
    vertices, normals, faces, _, _ = read_mesh(source)
    vertices = vertices.astype(np.float64)
    folds = fit_folds(vertices, faces, tree, binary, drop)
    for fold in folds:
        fold.update(narrow=narrow, radius=radius, clearance_reference=clearance_reference)
    moved = reshape(vertices, folds)
    normals, minimum = moved_normals(vertices, normals, folds)
    if minimum <= .008:
        raise ValueError(f"Non-invertible fold deformation (minimum Jacobian {minimum})")
    moved, normals = fair_surface(vertices, moved, normals, faces, folds)
    names, _ = bind_landmarks(tree, binary)
    attr = tree["meshes"][0]["primitives"][0]["attributes"]
    ids, weights = [accessor(tree, binary, attr[k]) for k in ("JOINTS_0", "WEIGHTS_0")]
    new_ids, new_weights = skin_weights(moved, faces, folds, names, ids, weights)
    for key, values in (("POSITION", moved @ TO_GLTF.T), ("NORMAL", normals @ TO_GLTF.T),
                        ("JOINTS_0", new_ids), ("WEIGHTS_0", new_weights)):
        target = accessor(tree, binary, attr[key])
        target[:] = values
        meta = tree["accessors"][attr[key]]
        if "min" in meta:
            meta["min"], meta["max"] = target.min(axis=0).tolist(), target.max(axis=0).tolist()
    destination.parent.mkdir(exist_ok=True, parents=True)
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir=destination.parent) as temp:
        raw = Path(temp) / "geometry.glb"
        save_glb(tree, binary, raw)
        clean = Path(temp) / "rig.glb"
        normalize(raw, clean)
        clean.replace(destination)
    return {"minimum_jacobian": minimum, "shoulder_drop_fraction_of_humerus": drop,
            "folds": [{k:(v.tolist() if isinstance(v, np.ndarray) else v) for k,v in f.items()} for f in folds]}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--shoulder-drop", type=float, default=.34)
    cli.add_argument("--narrow", type=float, default=.78)
    cli.add_argument("--fold-radius", type=float, default=.048)
    cli.add_argument("--clearance-reference", action="store_true")
    args = cli.parse_args()
    print(json.dumps(refine(args.source, args.destination, args.shoulder_drop, args.narrow, args.fold_radius, args.clearance_reference), indent=2))
