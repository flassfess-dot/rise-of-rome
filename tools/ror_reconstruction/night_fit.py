"""Fit one fixed skinned surface to a cycle of multi-view observations on the CPU."""
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d

from audit_export import normalize
from rig_gltf import read_mesh, write_rig


def controls(v, f, count):
    # Farthest point sampling along the mesh avoids transferring weights
    # directly across gaps (for example between a foot and the other leg).
    edges = np.unique(np.sort(np.vstack((f[:, :2], f[:, 1:], f[:, ::2])), axis=1), axis=0)
    a, b = edges.T
    length = np.linalg.norm(v[a]-v[b], axis=1)
    graph = sparse.csr_matrix((length, (a, b)), shape=(len(v), len(v)))
    graph = graph + graph.T
    nearest = np.full(len(v), np.inf)
    seed = int(np.linalg.norm(v-np.median(v, axis=0), axis=1).argmin())
    seeds, parents, rows = [], [], []
    for _ in range(min(count, len(v))):
        if not seeds:
            parent = -1
        elif not np.isfinite(nearest[seed]):
            parent = int(np.linalg.norm(v[seeds]-v[seed], axis=1).argmin())
        else:
            parent = int(np.argmin([row[seed] for row in rows]))
        parents.append(parent)
        seeds.append(seed)
        dist = dijkstra(graph, indices=seed)
        rows.append(dist)
        nearest = np.minimum(nearest, dist)
        seed = int(nearest.argmax())
    if not np.isfinite(nearest).all():
        raise ValueError("Too many disconnected components for the control rig")
    distances = np.stack(rows, axis=1)
    indices = distances.argsort(axis=1)[:, :4]
    ds = np.take_along_axis(distances, indices, axis=1)
    radius = max(.1, np.percentile(nearest, 90)*1.15)
    values = np.exp(-(ds/radius)**2)
    values /= values.sum(axis=1, keepdims=True)
    w = np.zeros_like(distances)
    np.put_along_axis(w, indices, values, axis=1)
    return parents, v[seeds], indices, values, w, a, b


def leg_guides(v, clouds, bind):
    # Side labels come from the standing game coordinates. In a split stride
    # a toe can cross the centre plane, so classify by both horizontal axes.
    traces = []
    for pts in clouds:
        low = pts[pts[:, 2] < 26]
        halves = [low[low[:, 0]*side > 4] for side in (-1, 1)]
        if min(map(len, halves)) < 12:
            return None
        traces.append([np.median(h, axis=0) for h in halves])
    traces = gaussian_filter1d(traces, .85, axis=0, mode="wrap")
    rest = traces[bind]
    sides = np.argmin(np.linalg.norm(v[:, None, :2]-rest[:, :2], axis=2), axis=1)
    # Above the knees rely on the observed target geometry.
    influence = np.clip((61-v[:, 2])/43, 0, 1)
    guides = (traces[:, sides]-rest[sides])*influence[None, :, None]
    return guides, np.clip((43-v[:, 2])/20, 0, 1)[:, None]*.8


def track(v, w, a, b, targets, bind, stiffness, tick, guides):
    weights = sparse.csr_matrix(w)
    delta = weights[a]-weights[b]
    # Penalize gradients of displacements instead of penalizing step length.
    lap = (delta.T @ delta).toarray()
    gram = (weights.T @ weights).toarray()
    count = len(targets)
    trees = [cKDTree(pts) for pts in targets]
    identity = np.eye(w.shape[1])
    solve = np.linalg.inv(gram + stiffness*lap + identity*.025)

    def refine(p, move, loops):
        target = targets[p]
        for _ in range(loops):
            xyz = v+weights@move
            # Reverse matches keep moving extremities from disappearing into
            # the larger torso. Cap the influence of single detached fragments.
            near = target[trees[p].query(xyz)[1]]
            rev = cKDTree(xyz).query(target)[1]
            many = np.bincount(rev, minlength=len(v))[:, None]
            accum = np.stack([np.bincount(rev, values, minlength=len(v))
                              for values in target.T], axis=1)
            offset = ((near-xyz)+(accum-xyz*many)*2)/(1+many*2)
            offset *= np.minimum(1, 10/(1e-6+np.linalg.norm(offset, axis=1, keepdims=True)))
            if guides is not None:
                desired, influence = guides
                offset += influence*(v+desired[p]-xyz-offset)
            move = solve @ (weights.T @ (xyz+offset-v))
        return move

    path = np.zeros((count, w.shape[1], 3))
    # Propagate from the bind pose in both directions. Smooth over the join.
    for sign in (1, -1):
        prev = last = path[bind]
        for k in range(1, (count+1)//2+1):
            p = (bind+sign*k) % count
            if k % 5 == 1:
                tick(f"Подгонка · {'→' if sign > 0 else '←'} {k}/{(count+1)//2}")
            move = refine(p, last+.55*(last-prev), 5)
            path[p] = (path[p]+move)/2 if sign < 0 and k*2 >= count-1 else move
            prev, last = last, move
    smooth = gaussian_filter1d(path, 1.05, axis=0, mode="wrap")
    moves = [refine(p, move, 4) for p, move in enumerate(smooth)]
    return gaussian_filter1d(moves, .65, axis=0, mode="wrap")


def bones(v, w, joints, moves):
    # Kabsch rotation and centroid per control patch. Solve translations
    # for the residual after applying the rotations in the skinning equation.
    gram = w.T @ w
    inverse = np.linalg.inv(gram+.02*np.eye(len(joints)))
    center = (w.T @ v)/w.sum(axis=0)[:, None]
    local = v[:, None, :] - center
    cross = (w[:, :, None]*local).transpose(1, 2, 0).copy()
    rotations, origins = [], []
    for move in moves:
        target = v+w@move
        u, _, vt = np.linalg.svd((cross @ target).transpose(0, 2, 1) + .5*np.eye(3))
        u[:, :, -1] *= np.linalg.det(u @ vt)[:, None]
        r = u @ vt
        per_vertex = (w @ r.reshape(len(joints), 9)).reshape(-1, 3, 3)
        residual = target - np.einsum("ijk,ik->ij", per_vertex, v)
        offset = inverse @ (w.T @ residual)
        rotations.append(r)
        origins.append(offset+np.einsum("ijk,ik->ij", r, joints))
    return np.array(rotations), np.array(origins)


def fit(unit, folder, clouds, meta, scale, tick):
    vertices, _, faces, _, _ = read_mesh(folder/"model.glb")
    v, weld = np.unique(vertices, axis=0, return_inverse=True)
    v = v.astype(float)/scale
    config = {"animals": (108, 1.8), "mounted": (118, 2.2), "chariots": (138, 3.5),
              "machines": (60, 16.), "workers": (86, 2.), "foot": (86, 2.)}
    count, stiffness = config.get(unit.group, (100, 2.))
    parents, joints, ids, weights, w, a, b = controls(v, weld[faces], count)
    targets = [pts[np.linspace(0, len(pts)-1, min(len(pts), 6500), dtype=int)] for pts in clouds]
    guides = leg_guides(v, clouds, meta["bind"]) if unit.group in ("workers", "foot") else None
    meta["foot_tracking"] = guides is not None
    moves = track(v, w, a, b, targets, meta["bind"], stiffness, tick, guides)
    world, pos = bones(v, w, joints, moves)
    parent_inv = world[:, parents[1:]].transpose(0, 1, 3, 2)
    local, rel = world.copy(), pos.copy()
    local[:, 1:] = parent_inv @ world[:, 1:]
    rel[:, 1:] = (parent_inv @ (pos[:, 1:]-pos[:, parents[1:]])[..., None])[..., 0]
    tips = joints.copy()
    tips[0, 2] += 5
    tips[1:] += .4*(joints[1:]-joints[parents[1:]])
    names = ["Root"] + [f"Control.{i:03d}" for i in range(1, len(joints))]
    write_rig(folder/"model.glb", folder/"raw.glb", names, parents, joints*scale, tips*scale,
              ids[weld], weights[weld], local, pos[:, 0]*scale, unit.ms, label=unit.name,
              translations=rel*scale)
    normalize(folder/"raw.glb", folder/"walk.glb")
    return len(joints)