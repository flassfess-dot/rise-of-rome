"""Event motion transfer on a fixed skin. Chronological frames are never wrapped."""
from dataclasses import replace
import json

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d

from night_fit import controls
from strata_batch.fit import blocks, observations, optimize, PROFILES
from strata_batch.links import load_link, terminal
from strata_batch.pose_priors import key_phases


def core(c):
    center = np.median(c, axis=0)
    d = np.linalg.norm(c-center, axis=1)
    return c[d <= np.quantile(d, .92)]


def signatures(clouds):
    # World-space extrema select takeoff, fullest extension, landing and recovery.
    # Include the extremes of thin equipment, even if it is a small fraction of torso area.
    theta = np.arange(12)*np.pi/12
    axes = np.vstack((np.stack((np.sin(theta), np.cos(theta), 0*theta), 1), [0., 0., 1.]))
    return np.stack([np.percentile(c @ axes.T, [.25, 30, 70, 99.75], axis=0).ravel() for c in clouds])


def sampled(points, limit):
    return points[::max(1, int(np.ceil(len(points)/limit)))]


def chamfer(a, b):
    # Weight the reverse direction to notice a missing weapon or outstretched arm.
    return (np.minimum(45, cKDTree(a).query(b)[0]).mean() * 1.35
            + np.minimum(45, cKDTree(b).query(a)[0]).mean())


def start_pose(rig, ref, row, plan, first):
    sources = [('walk', rig)]
    if plan.get('idle') and plan['idle'].get('accepted'):
        _, idle = load_link(row, plan['idle'], 'idle')
        if np.array_equal(idle.rest, rig.rest) and np.array_equal(idle.faces, rig.faces):
            sources.append(('idle', idle))
    choices = []
    scale = ref.orbit.meters_per_pixel
    for name, src in sources:
        poses = src.poses()/scale
        for k, posed in enumerate(poses):
            sample = sampled(posed, 2800)
            d = chamfer(sample, sampled(first, 2700))
            if row['name']=='axeman' and row['action']=='attack':
                # Prefer a source pose with the axe clear of the body.
                d += max(0., 71.+sample[:, 1].min())*.32
            # The idle rig may have its own deformation defects. Break close ties in favour
            # of the verified body, but let a markedly better stance win.
            choices.append((d+(1. if name == 'idle' else 0.), name, k, src, posed))
    distance, name, key, src, pose = min(choices, key=lambda a:a[0])
    return src, pose.astype(float), key, dict(start=name, key=key, initial_distance=float(distance))


def fall_path(v, clouds, keys, profile):
    """Fit a non-cyclic rotation sequence with a global dynamic programme over directions."""
    from scipy.spatial.transform import Slerp
    body = core(sampled(v, 2800))
    pivot = np.median(body, 0)
    local = sampled(body-pivot, 660)
    height = max(1., np.ptp(np.percentile(body[:, 2], [4, 96])))
    identity = np.eye(3)
    rotations, costs, predecessors = [], [], []
    for h, k in enumerate(keys):
        cloud = core(clouds[k])
        target = sampled(cloud-np.median(cloud, 0), 700)
        fraction = np.ptp(np.percentile(cloud[:, 2], [4, 96]))/height
        tilt = np.arccos(np.clip(fraction-.09, 0., 1.))
        angles = np.unique(np.clip([tilt-.36, tilt, tilt+.28], .12, 1.64))
        axes = np.arange(12) * np.pi/6
        if profile == 'tumble':
            angles = np.unique(np.r_[angles, np.pi/2, 1.87])
        rots = [identity] + [Rotation.from_rotvec(t*np.array([np.sin(a), np.cos(a), 0.])).as_matrix()
                            for t in angles for a in axes]
        rots = np.stack(rots)
        energy = np.array([chamfer(local @ r.T, target) for r in rots])
        if not h:
            energy[1:] += 25.
        else:
            # Penalize abrupt changes of the fall axis. Do not mix the last pose with the first.
            change = np.square(rots[:, None]-rotations[-1][None]).sum((2, 3))
            trans = costs[-1][None, :] + (3.4 if profile == 'collapse' else 2.)*change
            predecessors.append(trans.argmin(1))
            energy += trans.min(1)
        costs.append(energy)
        rotations.append(rots)
    best = [int(costs[-1].argmin())]
    for prev in predecessors[::-1]:
        best.insert(0, int(prev[best[0]]))
    picked = Rotation.from_matrix(np.stack([r[b] for r,b in zip(rotations, best)]))
    return Slerp(keys, picked)(np.arange(len(clouds))).as_matrix()


def control_track(rig, v, clouds, keys, rotations, profile, stiffness, colour, ref, static=False):
    """Three-dimensional control patches, with a reverse term for sparse extremities."""
    from strata_batch.adapt import colour_features
    count = min(len(v), max(blocks(rig.faces, len(v))+24, 245 if static else 184))
    _, _, _, _, dense, a, b = controls(v, rig.faces, count)
    w = sparse.csr_matrix(dense)
    diff = w[a]-w[b]
    # Subsample only the correspondence solve. The silhouette fit below includes every vertex.
    ids = np.linspace(0, len(v)-1, min(len(v), 7800), dtype=int)
    h = w[ids]
    regularizer = (diff.T@diff).toarray()*(len(ids)/len(v))
    inverse = np.linalg.inv((h.T@h).toarray()+stiffness*regularizer+.015*np.eye(count))
    centroid = np.median(core(v), axis=0)
    anchors, fields = [], []
    poses = []
    for k, (cloud, rot) in enumerate(zip(clouds, rotations)):
        center = np.median(core(cloud), axis=0)
        anchor = (v-centroid) @ rot.T + center
        poses.append(anchor)
        target = sampled(cloud, 4400)
        src, dst = None, target
        if colour > .02:
            src, tex = colour_features(rig, ref, target, k)
            src = colour*src[ids]
            dst = np.column_stack((target, colour*tex))
        fields.append((target, cKDTree(dst), dst, src))

    def solve(k, prior, steps, phase):
        move = prior.copy()
        target, tree, dst, src = fields[k]
        anchor = poses[k][ids]
        rigidity = .09 if k in keys else .19
        if static:
            rigidity = .025
        for _ in range(steps):
            points = anchor + h@move
            query = points if src is None else np.column_stack((points, src))
            nn = target[tree.query(query)[1]]
            reverse = cKDTree(query).query(dst)[1]
            n = np.bincount(reverse, minlength=len(points))[:, None]
            accum = np.stack([np.bincount(reverse, col, minlength=len(points)) for col in target.T], 1)
            # Prefer the visible endpoint of a weapon over a match buried in the torso.
            push = 3.8 if k in keys or profile in ('swing','tumble') else 2.2
            offset = ((nn-points)+push*(accum-points*n))/(1+push*n)
            limit = 14. if phase == 'coarse' else 6.
            offset *= np.minimum(1, limit/(np.linalg.norm(offset, axis=1, keepdims=True)+1.e-6))
            data = points+offset-anchor
            move = inverse @ (h.T @ ((1.-rigidity)*data + rigidity*(h@prior)))
        return move

    # Establish independent anchors including the last phase, then propagate from BOTH
    # sides. Large pose changes do not have to survive a single forward tracking pass.
    zero = np.zeros((count, 3))
    anchor_moves = {}
    for k in keys:
        init = zero if not anchors else .55*anchors[-1] @ rotations[previous] @ rotations[k].T
        move = solve(k, init, 19 if static else 12, 'coarse')
        anchors.append(move)
        anchor_moves[k] = move
        previous = k
    moves = np.zeros((len(clouds), count, 3))
    for k in keys:
        moves[k] = anchor_moves[k]
    for start, stop in zip(keys, keys[1:]):
        if stop-start < 2:
            continue
        x, y = moves[start], moves[stop]
        for k in range(start+1, stop):
            x = solve(k, x @ rotations[k-1] @ rotations[k].T, 3, 'fine')
            moves[k] = x*(stop-k)/(stop-start)
        for k in range(stop-1, start, -1):
            y = solve(k, y @ rotations[k+1] @ rotations[k].T, 3, 'fine')
            moves[k] += y*(k-start)/(stop-start)
    filtered = gaussian_filter1d(moves, .65, axis=0, mode='nearest')
    filtered[keys] = moves[keys]
    return np.stack([p+w@m for p, m in zip(poses, filtered)]).astype('f')


def event_motion(rig, ref, profile, row, log, plan, out):
    knobs = plan.get('controls', {})
    original = PROFILES[profile]
    cfg = replace(original, steps=max(100, int(original.steps*knobs.get('effort',1.))),
                  stiffness=original.stiffness*knobs.get('stiffness', 1.),
                  smooth=original.smooth*knobs.get('temporal',1.),
                  radius=min(18., original.radius*knobs.get('radius',1.)))
    scale = ref.orbit.meters_per_pixel
    weak = knobs.get('weak_view', 1.)
    colour = knobs.get('colour', .32 if profile in ('swing','tumble','drape') else .0)
    if row['action'] == 'decay':
        src, seed_m, frames = terminal(row, ref, plan['death'], rig, out)
        seed = seed_m/scale
        keys = [0]
        meta = dict(start='death', key=frames[0])
        if profile == 'settle':
            q = seed
        else:
            q = control_track(rig, seed[0], observations(ref), keys, [np.eye(3)], profile,
                              cfg.stiffness, colour, ref, static=True)
    else:
        clouds = observations(ref)
        keys = key_phases(signatures(clouds), 9 if row['action']=='attack' else 11)
        src, v, key, meta = start_pose(rig, ref, row, plan, clouds[0])
        if row['action'] == 'death':
            rotations = fall_path(v, clouds, keys, profile)
            meta['tilt_degrees'] = np.rad2deg(np.arccos(rotations[:, 2, 2].clip(-1, 1))).tolist()
        else:
            rotations = np.tile(np.eye(3), (ref.period, 1, 1))
        q = control_track(rig, v, clouds, keys, rotations, profile, cfg.stiffness, colour, ref)
        seed = np.broadcast_to(v.astype('f'), q.shape).copy()
        frames = [key]*ref.period
    rigid = None
    if row['name'] == 'axeman' and row['action'] == 'attack':
        from strata_batch.weapon import track_axe
        meta['blade'], rigid = track_axe(src, v, clouds, ref, q)
    meta.update(keys=keys, phases=ref.period, profile=profile, colour=colour, directions=32)
    (out/'tracking.json').write_text(json.dumps(meta, indent=2))
    log(f"initial {meta['start']} keys {keys}")
    fitted = optimize(rig, ref, q, profile, row, log, seed, cfg, weak)
    if rigid is not None:
        # Keep a nearly rigid head. Limit independent point travel after aligning the
        # whole blade to the refined fit. Preserve grip continuity at the handle.
        from strata_batch.weapon import rotation_fit
        for k, row_points in enumerate(fitted):
            a, b = q[k, rigid], row_points[rigid]
            aligned = (a-a.mean(0)) @ rotation_fit(a, b) + b.mean(0)
            delta = b-aligned
            row_points[rigid] = aligned+delta*np.minimum(1., 1.65/
                np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), .001))
    return src, fitted*scale, frames
