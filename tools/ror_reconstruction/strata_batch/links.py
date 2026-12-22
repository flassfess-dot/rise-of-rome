"""Cross-action dependencies. A still corpse uses the last visible death key, never a walk key."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from night_worker import sha
from strata_batch.sources import ACCEPTABLE, OUT, References, read


def companion(row, rows, action):
    candidates = [r for r in rows if r['state'] in ACCEPTABLE and r['action'] == action
                  and r['name'] == row['name'] and r.get('model_sha') == row.get('model_sha')]
    same = [r for r in candidates if (r.get('variant') or '') == (row.get('variant') or '')]
    if len(same) == 1:
        return same[0]
    return candidates[0] if len(candidates) == 1 else None


def source_link(row, rows, jobs, action):
    parent = companion(row, rows, action)
    if parent is None:
        return None
    key = parent['id']
    job = jobs[key]
    if 'path' not in job:
        return None
    # A better mean score for the death clip does not imply a better final pose.
    # Retain previously exported endpoints as possible starting points.
    folder = OUT/'jobs'/key
    candidates = []
    for f in folder.glob('*/result.json'):
        try:
            result = read(f)
            p = f.parent/'model.glb'
            if (not p.is_file() or result['source'] != parent['sha256']
                    or not result['checks']['rig'] or not result['checks']['replay']
                    or not result['checks']['export']):
                continue
            scores = np.load(f.parent/'iou.npy', allow_pickle=False)
            if scores.shape != (32, parent['frames']) or not np.isfinite(scores).all():
                continue
            value = float(scores[:, -1].mean()) if action == 'death' else float(scores.mean())
            candidates.append((result['accepted'], value, str(p), result['sha']))
        except (OSError, KeyError, ValueError):
            continue
    for accepted, value, path, digest in sorted(candidates, reverse=True):
        if sha(Path(path)) == digest:
            return dict(id=key, action=action, model=Path(path).relative_to(OUT).as_posix(),
                        sha=digest, source=parent['sha256'], confidence=value, accepted=accepted)
    return None


def load_link(row, link, action):
    from strata_batch.rig import Rig
    parent = companion(row, read(OUT/'inventory.json'), action)
    if not parent or parent['id'] != link['id'] or parent['sha256'] != link['source']:
        raise ValueError('Stale action pairing')
    path = (OUT/link['model']).resolve()
    if (not path.is_relative_to((OUT/'jobs'/parent['id']).resolve()) or path.name != 'model.glb'
            or sha(path) != link['sha']):
        raise ValueError('Changed action checkpoint')
    donor = Rig(path)
    if donor.count != parent['frames']:
        raise ValueError('Mismatched action phases')
    return parent, donor


def aligned_masks(a, k, b, j):
    def extent(ref):
        w = ref.orbit.canvas_size
        x, y = [int(x+.5) for x in ref.orbit.anchor]
        return x, y, w-x, w-y
    left, top, right, bottom = map(max, zip(extent(a), extent(b)))
    def side(ref, phase):
        x, y, _, _ = extent(ref)
        s = ref.orbit.canvas_size
        out = np.zeros((32, top+bottom, left+right), bool)
        out[:, top-y:top-y+s, left-x:left-x+s] = ref.masks(phase)>127
        return out
    return side(a, k), side(b, j)


def terminal(row, ref, link, base, out):
    from strata_batch.pose_priors import match_tail
    parent, rig = load_link(row, link, 'death')
    if row['action'] != 'decay' or ref.period != 1 or row['mode'] != 'static':
        raise ValueError('Expected a single remains pose')
    if not np.array_equal(base.faces, rig.faces) or not np.array_equal(base.rest, rig.rest):
        raise ValueError('Incompatible death rig')
    death = References(parent)
    key = rig.count-1
    match = match_tail(*aligned_masks(death, key, ref, 0))
    match.update(death=parent['id'], key=key, parent_sha=link['sha'],
                 prior_accepted=link['accepted'], projected_end=link['confidence'])
    (out/'handoff.json').write_text(json.dumps(match, indent=2))
    q = np.vstack([v[p.ids] for p, v in zip(rig.parts, rig.decode(key))])[None]
    return rig, q, [key]


def freeze(rig, k, row, dest):
    """Preserve the exact sampled transforms, normals and pre-skin morphs, with a final hold."""
    from copy import deepcopy
    from refine_correct_glb import append_array
    from strata_batch.rig import compact
    data = bytearray(rig.binary)
    t = deepcopy(rig.tree)
    clip, = t['animations']
    clip['name'] = row['id']
    dt = row['check_ms']*.001
    timeline = append_array(t, data, [0., dt], 'SCALAR')
    t['accessors'][timeline].update(min=[0.], max=[float(np.float32(dt))])
    done = set()
    for c in clip['channels']:
        if c['sampler'] in done:
            continue
        done.add(c['sampler'])
        s = clip['samplers'][c['sampler']]
        key = c['target']['node'], c['target']['path']
        vals = rig.keys[key][[k, k]]
        kind = t['accessors'][s['output']]['type']
        s['input'] = timeline
        s['output'] = append_array(t, data, vals.ravel() if kind == 'SCALAR' else vals, kind)
        if kind == 'VEC3':
            t['bufferViews'][-1].pop('target', None)
    compact(t, data, dest)
