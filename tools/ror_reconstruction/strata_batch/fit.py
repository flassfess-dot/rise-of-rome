"""Bounded, local tools available to the Strata planner. All distances here are in pixels."""
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from night_fit import controls
from night_hull import carve, native, surface
from refine_source import ROOT


@dataclass(frozen=True)
class Profile:
    purpose: str
    stiffness: float
    steps: int
    radius: float
    smooth: float


PROFILES = {
    'strike': Profile('strike, timed stance / peak / recovery with full-view silhouette fitting', 2., 320, 9., .48),
    'swing': Profile('weapon arc and colour-guided moving extremities', 1.15, 375, 12., .34),
    'lunge': Profile('large reach through flexible controls and weaker damping', .8, 460, 14., .22),
    'recover': Profile('conservative follow-through with stronger pose regularization', 3.8, 280, 5., .83),
    'collapse': Profile('continuous full-body tilt ending in the observed prone pose', 1.9, 320, 10., .56),
    'tumble': Profile('wider tilt range and material-guided tracking in both directions', 1.2, 400, 12., .35),
    'landing': Profile('flexible registration at the landing, refine the last limb motions', .78, 450, 15., .32),
    'fall_track': Profile('stiffer fallback for multipart bodies and large equipment', 5., 340, 7., .72),
    'settle': Profile('refine exact final death key against remains from all 32 directions', 4., 440, 12., .5),
    'drape': Profile('match final death key to 3D remains surface with chroma constraints', 1.5, 400, 10., .5),
    'surface': Profile('stronger geometry refit of terminal pose to 32 remains silhouettes', .8, 520, 15., .5),
    'anchor': Profile('keep a single verified source pose intact for a static object', 1., 0, 0, 0),
    'neutral': Profile('low motion, closest standing pose and conservative contour fit', 6., 115, 2.8, .68),
    'track': Profile('bidirectional surface correspondences, mobile articulated body', 2., 155, 4., .48),
    'reach': Profile('large limb or weapon excursion, flexible hull tracking', .85, 210, 6., .32),
    'fall': Profile('progressive rigid fall then noncyclic surface tracking', 2.2, 185, 5., .54),
    'rigid': Profile('preserve equipment, architecture, machinery, hull or wheel shape', 22., 115, 1.2, .75),
    'guard': Profile('damp local changes and temporal acceleration to limit penetrations', 12., 165, .62, .85),
    'detail': Profile('refine prior result, emphasize weak views and thin contours', 4., 300, 1.85, .27),
    'precision': Profile('fine correction of an existing high quality motion', 10., 220, .45, .52),
}


def observations(ref):
    lib = native(ROOT)
    o = ref.orbit
    step = max(1., o.volume_max[0]*2/166, o.volume_max[2]/184)
    result = []
    for k in range(ref.period):
        vol, off = carve(lib, o, ref.masks(k), ref.angle, step)
        pts = surface(vol, off, step)
        result.append(pts[np.linspace(0, len(pts)-1, min(len(pts), 7200), dtype=int)])
    return result


def blocks(faces, n):
    edges = np.vstack((faces[:, :2], faces[:, 1:], faces[:, ::2]))
    graph = sparse.csr_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    return sparse.csgraph.connected_components(graph, directed=False, return_labels=False)


def coarse(rig, ref, profile, row, settings, colour):
    """Match a control lattice to all 32-view hulls, retaining one rest surface and UV atlas."""
    scale = ref.orbit.meters_per_pixel
    original = rig.poses()/scale
    clouds = observations(ref)
    # Choose one phase by bidirectional correspondence to the first observation.
    tree = cKDTree(clouds[0])
    def energy(x):
        sample = x[::max(1, len(x)//6000)]
        return tree.query(sample)[0].mean() + cKDTree(sample).query(clouds[0])[0].mean()
    key = min(range(len(original)), key=lambda k: energy(original[k]))
    v = original[key].astype(float)
    if profile == 'anchor':
        if len(clouds) != 1:
            raise ValueError('Anchor is only for a still pose')
        return v[None].astype('f'), [key]
    parts = blocks(rig.faces, len(v))
    count = min(len(v), max(128 if settings.stiffness > 3 else 186, parts+48))
    _, _, _, _, dense, a, b = controls(v, rig.faces, count)
    w = sparse.csr_matrix(dense)
    diff = w[a]-w[b]
    inv = np.linalg.inv((w.T@w + settings.stiffness*(diff.T@diff)).toarray()+.03*np.eye(count))
    start = v.mean(0)
    last = np.zeros((count, 3))
    solved, anchors = [], []
    for k, cloud in enumerate(clouds):
        if profile == 'fall':
            # Estimate tilt from observed height. Choose the falling direction from the data.
            extent = np.ptp(cloud[:, 2]) / max(1., np.ptp(v[:, 2]))
            angle = np.arccos(np.clip(extent-.08, 0, 1))
            if k == 0 or angle > .14:
                tree = cKDTree(cloud)
                tries = []
                for i in range(8):
                    axis = np.array([np.sin(i*np.pi/4), np.cos(i*np.pi/4), 0])
                    rot = Rotation.from_rotvec(axis*angle).as_matrix()
                    x = (v-start) @ rot.T + cloud.mean(0)
                    distance = tree.query(x[::12])[0].mean()
                    if anchors:
                        distance += .35 * np.linalg.norm(x[::12]-anchors[-1][::12], axis=1).mean()
                    tries.append((distance, x))
                anchor = min(tries, key=lambda a: a[0])[1]
            else:
                anchor = v
        else:
            anchor = v
        anchors.append(anchor)
        if colour > .01:
            from strata_batch.adapt import colour_features
            body, target = colour_features(rig, ref, cloud, k)
            cloud_keys = np.column_stack((cloud, target*colour))
        else:
            cloud_keys = cloud
        tree = cKDTree(cloud_keys)
        move = last.copy()
        for iteration in range(13 if k == 0 else 6):
            xyz = anchor + w@move
            keys = np.column_stack((xyz, body*colour)) if colour > .01 else xyz
            near = cloud[tree.query(keys)[1]]
            rev = cKDTree(keys).query(cloud_keys)[1]
            many = np.bincount(rev, minlength=len(xyz))[:, None]
            accum = np.stack([np.bincount(rev, c, minlength=len(v)) for c in cloud.T], axis=1)
            offset = ((near-xyz) + (accum-xyz*many)*2)/(1+many*2)
            offset *= np.minimum(1, 8/(1e-6+np.linalg.norm(offset, axis=1, keepdims=True)))
            move = inv @ (w.T @ (xyz + offset - anchor))
        solved.append(move)
        last = move
    mode = 'wrap' if row['mode'] == 'loop' else 'nearest'
    smooth = gaussian_filter1d(np.asarray(solved), settings.smooth, axis=0, mode=mode)
    points = np.stack([x+w@m for x, m in zip(anchors, smooth)]).astype('f')
    return points, [key]*ref.period


def optimize(rig, ref, q, profile, row, log, seed, cfg, weak_view):
    """All objective and gradient evaluations use the full view set; CPU replay decides acceptance."""
    import torch
    from refine_contours import Silhouettes, gpu
    model = Silhouettes(ref, ref.angle, SimpleNamespace(vertices=rig.rest, faces=rig.faces))
    x = gpu(q)
    edges = model.edges[:, :2].long()
    a, b = edges.T
    degree = torch.bincount(edges.flatten(), minlength=len(rig.rest)).float().clamp_min(1.)[None, :, None]
    base = (x[:, a]-x[:, b]).norm(dim=-1, keepdim=True).clamp_min(.01)
    def bound(u, limit):
        return u*(limit/u.norm(dim=-1, keepdim=True).clamp_min(1.e-7)).clamp_max(1.)
    def diffuse(u):
        s = torch.zeros_like(u)
        s.index_add_(1, a, u[:, b])
        s.index_add_(1, b, u[:, a])
        return s / degree
    def temporal(u):
        prev, nxt = u.roll(1, 0), u.roll(-1, 0)
        if row['mode'] != 'loop':
            prev[0], nxt[-1] = u[0], u[-1]
        return .5*(prev+nxt)-u
    best, last, quality = x, x, -1.
    priority = torch.ones((ref.period, 32), device='cuda')
    for i in range(cfg.steps+1):
        frac = i / cfg.steps
        grad, score = model.forces(last, limit=1.1+min(4., cfg.radius)*(1-frac)**2,
                                   fine=1.1+2.9*(1-(1-frac)**2), per_view=True, priority=priority)
        if not i or i % 10 == 0 or i == cfg.steps:
            avg = float(score.mean())
            if not np.isfinite(avg):
                raise ValueError('Undefined silhouette fit')
            if avg > quality:
                best, quality = last, avg
            if i % 50 == 0 or i == cfg.steps:
                log(f'iteration={i} IoU={avg:.7f} lowest={float(score.min()):.7f}')
        if i == cfg.steps:
            break
        if weak_view:
            priority = 1.+(score.mean(1, keepdim=True)-score).clamp(0, .1)*12*weak_view
        g = grad
        for _ in range(3 if frac < .55 else 1):
            g = .4*g+.6*diffuse(g)
        step = min(.092, cfg.radius*.04)*(1-frac)**1.35+.00042
        current = last - step*g/g.norm(dim=-1, keepdim=True).clamp_min(.0018)
        change = current-x
        change += .10*cfg.smooth*(1-frac)**2*temporal(change)
        change += .09*(1-frac)**2*(diffuse(change)-change)
        current = x+bound(change, cfg.radius)
        # Keep edge lengths close to the fitted pose. No welding across object boundaries.
        diff = current[:, a]-current[:, b]
        length = diff.norm(dim=-1, keepdim=True).clamp_min(.0001)
        ratio = (length/base).clamp(.86, 1.14) if profile != 'guard' else (length/base).clamp(.96, 1.04)
        delta = diff*(1.-ratio*base/length)
        acc = torch.zeros_like(x)
        acc.index_add_(1, a, -delta)
        acc.index_add_(1, b, delta)
        last = x+bound(current + .66*acc/degree-x, cfg.radius)
    if quality >= .949:
        # Keep low-score diagnostic exports. For dense candidates the optional CUDA
        # repair is tiled with a shared boundary pose. Blender still checks every interval.
        best = repair(model, best, gpu(seed), row, log)
    return best.cpu().numpy()


def solve(rig, ref, profile, row, log, warm=None, controls=None):
    knobs = controls or {}
    orig = PROFILES[profile]
    cfg = replace(orig, stiffness=orig.stiffness*knobs.get('stiffness', 1.),
                  radius=min(13., orig.radius*knobs.get('radius', 1.)),
                  smooth=orig.smooth*knobs.get('temporal', 1.),
                  steps=int(orig.steps*knobs.get('effort', 1.)))
    weak = knobs.get('weak_view', 1. if profile in ('detail','reach') else 0.)
    scale = ref.orbit.meters_per_pixel
    if row['original'] or warm is not None:
        source = warm if warm is not None else rig
        q = source.poses()/scale
        frames = list(range(ref.period))
        if not row['original']:
            # For a retargeted warm start use its actual rotations as well.
            rig = source
        if len(q) != ref.period:
            raise ValueError('Incorrect warm start timeline')
    else:
        q, frames = coarse(rig, ref, profile, row, cfg, knobs.get('colour', 0.))
    if profile == 'anchor':
        fitted = q
    else:
        seed = rig.poses()[frames]/scale
        fitted = optimize(rig, ref, q, profile, row, log, seed, cfg, weak)
    return rig, fitted*scale, frames

def separate(model, fit, seed, row, log):
    """Repair crossings, then back off unsafe patches towards a collision-free reference."""
    from refine_contact import Contact, detect
    import torch

    f = model.faces
    edges = model.edges[:, :2].long()
    def sample(q):
        right = q.roll(-1, 0)
        if row['mode'] != 'loop':
            right[-1] = q[-1]
        return torch.stack((q, .5*(q+right)), dim=1).flatten(0, 1).contiguous()
    current = fit.clone()
    contact = Contact(model)
    first = len(detect(model.k, sample(current), f))
    if not first:
        return current
    log(f'collisions before repair {first}')
    best = first
    saved = current
    # Recompute the active set. Keep the displacement field local to intersecting faces.
    for i in range(16):
        for j in range(4):
            candidate = current.detach().requires_grad_(True)
            xyz = sample(candidate)
            if j == 0:
                hits = len(contact.refresh(xyz.detach()))
                if hits < best:
                    best, saved = hits, current
                if not hits:
                    return current
            grad, = torch.autograd.grad(contact.loss(xyz), candidate)
            current = (current-grad*(.09/grad.norm(dim=2, keepdim=True).clamp_min(.44))).detach()
    # Fast local rollback for residual contacts that cannot be separated by a small shift.
    current = saved
    if len(detect(model.k, sample(seed), f)):
        log(f'no clean fallback; remaining {best}')
        return saved
    mask = torch.zeros(current.shape[:2], device='cuda')
    for i in range(14):
        hits = detect(model.k, sample(current), f)
        if len(hits) == 0:
            return current
        t, a, b = hits.T
        vertices = torch.cat((f[a], f[b]), dim=1).long()
        mask[t[:, None]//2, vertices] = 1.
        end = ((t+1)//2) % len(mask)
        mask[end[:, None], vertices] = 1.
        x, y = edges.T
        for _ in range(3+i//3):
            previous = mask.clone()
            mask.scatter_reduce_(1, x.expand(len(mask), -1), .86*previous[:, y], reduce='amax')
            mask.scatter_reduce_(1, y.expand(len(mask), -1), .86*previous[:, x], reduce='amax')
        current = torch.lerp(saved, seed, mask[..., None])
    # Never discard the measured candidate in favour of a blind fallback.
    return saved

def repair(model, fit, seed, row, log):
    """Bound memory used by separating-plane proposals for very dense contact sets."""
    try:
        return separate(model, fit, seed, row, log)
    except RuntimeError as exc:
        if 'Too many contacts for the current batch' not in str(exc):
            raise
    if len(fit) < 3:
        log('Contact buffer saturated on a single interval. Keep the candidate for independent QA.')
        return fit
    log(f'Splitting dense contact set at {len(fit)} keys')
    split = len(fit)//2
    partial = dict(row, mode='event')
    left = repair(model, fit[:split+1], seed[:split+1], partial, log)
    right = repair(model, fit[split:], seed[split:], partial, log)
    import torch
    seam = .5*(left[-1:]+right[:1])
    return torch.cat([left[:-1], seam, right[1:]], dim=0)
