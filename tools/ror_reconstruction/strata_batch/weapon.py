"""Track the double-bladed axe from indexed sprite colours and handle geometry."""
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def steel(rgb):
    return (np.ptp(rgb, axis=-1)<12) & (rgb.mean(-1)>80)


def bind(rig, v):
    p, = rig.parts
    tex = rig.images[p.mat]
    u, y = np.rint(p.uv[p.ids].clip(0, 1)*(np.array(tex.shape[1::-1])-1)).astype(int).T
    # The blade is the dominant neutral metal patch in this unit's atlas.
    ids = np.flatnonzero(steel(tex[y, u].astype(float)))
    center = np.median(v[ids], axis=0)
    ids = ids[np.linalg.norm(v[ids]-center, axis=1)<32.]
    if len(ids) < 70:
        raise ValueError('Blade region too small')
    f = rig.faces
    a, b = np.unique(np.sort(np.vstack((f[:, :2], f[:, 1:], f[:, ::2])), axis=1), axis=0).T
    graph = sparse.csr_matrix((np.linalg.norm(v[a]-v[b], axis=1), (a, b)), shape=(len(v), len(v)))
    d = sparse.csgraph.dijkstra(graph+graph.T, indices=ids, min_only=True)
    return ids, d


def observe(points, ref, k):
    votes = np.zeros(len(points), int)
    for d in range(32):
        xy = points @ ref.orbit.basis(d, ref.angle)[:2].T+ref.orbit.anchor
        u, y = np.rint(xy).astype(int).T
        im = np.asarray(ref.frame(d, k))
        votes += steel(im[y, u, :3].astype(float)) & (im[y, u, 3]>127)
    candidates = points[votes >= max(7, min(14, int(votes.max())-9))]
    if len(candidates) < 12:
        return None
    center = np.median(candidates, 0)
    candidates = candidates[np.linalg.norm(candidates-center, axis=1)<31.]
    return candidates if len(candidates)>=12 else None


def rotation_fit(src, dst):
    u, _, vt = np.linalg.svd((src-src.mean(0)).T @ (dst-dst.mean(0)))
    u[:, -1] *= np.linalg.det(u @ vt)
    return u @ vt


def align(a, b):
    a = a/max(1.e-8, np.linalg.norm(a))
    b = b/max(1.e-8, np.linalg.norm(b))
    axis = np.cross(a, b)
    return Rotation.from_rotvec(axis*np.arctan2(np.linalg.norm(axis), a@b)/
                                max(np.linalg.norm(axis), 1.e-8)).as_matrix().T


def track_axe(rig, v, clouds, ref, q):
    ids, d = bind(rig, v)
    blade = v[ids]
    center = blade.mean(0)
    blade = blade-center
    _, source_axes = np.linalg.eigh(np.cov(blade.T))
    shaft = v[(d>=12) & (d<35)][::4]-center
    def band(arr, x):
        return np.median(arr[(d>=x-2)&(d<x+2)], axis=0)
    wrist0 = band(v, 33.)
    elbow0 = band(v, 50.)
    shoulder0 = band(v, 69.)
    weights = np.clip((d[:, None]-30.)/12., 0, 1)
    bend = np.clip((d[:, None]-44.)/14., 0, 1)
    fade = np.clip((d[:, None]-56.)/16., 0, 1)
    history = []
    prev = None
    for k, cloud in enumerate(clouds):
        patch = observe(cloud, ref, k)
        if patch is None:
            continue
        tree = cKDTree(cloud)
        target = cKDTree(patch)
        _, axes = np.linalg.eigh(np.cov(patch.T))
        trials = []
        for order in ([0,1,2], [0,2,1]):
            for x in (-1, 1):
                for y in (-1, 1):
                    rot = source_axes @ np.diag([x,y,1]) @ axes[:, order].T
                    if np.linalg.det(rot) < 0:
                        rot = source_axes @ np.diag([x,y,-1]) @ axes[:, order].T
                    origin = patch.mean(0)
                    for _ in range(4):
                        fit = blade[::3]@rot+origin
                        matches = patch[target.query(fit)[1]]
                        rot = rotation_fit(blade[::3], matches)
                        origin = matches.mean(0)-blade[::3].mean(0)@rot
                    loc = blade[::3]@rot+origin
                    err = target.query(loc)[0].mean() + cKDTree(loc).query(patch)[0].mean()
                    err += 1.5*tree.query(shaft@rot+origin)[0].mean()
                    if prev is not None:
                        err += .4*np.linalg.norm(rot-prev)
                    trials.append((err, rot, origin))
        err, rot, origin = min(trials, key=lambda a:a[0])
        prev = rot
        tool = (v-center)@rot+origin
        wrist = (wrist0-center)@rot+origin
        shoulder = band(q[k], 69.)
        # Pick an elbow on the joint circle with measured surface support.
        delta = shoulder-wrist
        length = max(1.e-6, np.linalg.norm(delta))
        axis = delta/length
        other = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
        other /= np.linalg.norm(other)
        r = np.sqrt(max(0., 29.**2-.25*length**2))
        t = np.arange(24)[:, None]*(2*np.pi/24)
        elbows = (shoulder+wrist)*.5 + r*(np.sin(t)*other + np.cos(t)*np.cross(axis, other))
        cost = sum(tree.query(e)[0] for e in (elbows, (elbows+wrist)/2, (elbows+shoulder)/2))
        elbow = elbows[cost.argmin()]
        fore = (v-wrist0)@align(elbow0-wrist0, elbow-wrist)+wrist
        upper = (v-elbow0)@align(shoulder0-elbow0, shoulder-elbow)+elbow
        arm = (1-weights)*tool+weights*((1-bend)*fore+bend*upper)
        q[k] = arm*(1-fade)+q[k]*fade
        history.append(dict(phase=k, samples=len(patch), cost=float(err), center=origin.tolist()))
    return history, d <= 23
