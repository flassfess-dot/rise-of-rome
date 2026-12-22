"""Constrain the local critic to geometric parameters. Model text is never run as code."""
import json
import math

from strata_batch.sources import OUT, read
from strata_batch.planner import local_send

BOUNDS = dict(stiffness=(.55, 2.), radius=(.6, 2.8), temporal=(.25, 1.4),
              weak_view=(0., 4.), colour=(0., 1.), effort=(.85, 1.8))


def bounded(data):
    if not isinstance(data, dict) or set(data) != set(BOUNDS):
        raise ValueError('Missing control')
    for key, (low, high) in BOUNDS.items():
        v = data[key]
        if type(v) not in (int, float) or not math.isfinite(v) or not low <= v <= high:
            raise ValueError('Out-of-range control')
    return data


def tune(job, plan, send=local_send):
    if not job.get('path') or plan['profile'] == 'anchor':
        return
    folder = (OUT/job['path']).parent
    best = read(folder/'result.json')
    stats = dict(unit=job['name'], action=job['action'], profile=plan['profile'],
                 prior=job['best_profile'], mean=best['mean'], worst=best['worst'],
                 views=[round(x, 5) for x in best['views']], measured=best['geometry_checked'],
                 failed=best['failed'] if best['geometry_checked'] else ['IoU below target'],
                 source=job.get('evidence'), prior_controls=job.get('decisions', [{}])[-1].get('controls'),
                 warm_start=bool(plan.get('warm')), bounds=BOUNDS)
    if (folder/'geometry.json').is_file():
        m = read(folder/'geometry.json')
        stats['crossings'] = [max(m['hits']), m['rest_pairs']]
    prompt = ('You tune a 3D skeletal solver after a rejected GLB. Select all six controls within the bounds '
              'to reach at least .95 mean across 32 views without mesh intersections. stiffness is spatial '
              'rigidity multiplier, radius is allowed displacement multiplier, temporal is acceleration damping '
              'multiplier. weak_view amplifies the weakest directions (zero means no extra emphasis). '
              'colour weights correspondence using visible sprite colours for tracking from scratch, '
              'irrelevant on warm start. effort scales optimization iterations. Multipliers default to 1. '
              'Return only a JSON object mapping these six names to numeric values. No reasoning in the answer.')
    messages = [dict(role='system', content=prompt), dict(role='user', content=json.dumps(stats))]
    for _ in range(2):
        try:
            msg, tokens = send(messages)
            plan['controls'] = bounded(json.loads(msg['content']))
            plan['tuning_usage'] = {k:int(tokens[k]) for k in ('prompt_tokens', 'completion_tokens')}
            return
        except (ValueError, KeyError, TypeError):
            continue
    raise ValueError('Local calibration was malformed')


def colour_features(rig, ref, cloud, phase):
    """Match material chroma at visible surfaces. Avoid dragging a weapon towards skin."""
    import numpy as np
    o = ref.orbit
    rgb = np.zeros_like(cloud)
    count = np.zeros((len(cloud), 1), 'f')
    for d in range(32):
        p = cloud @ o.basis(d, ref.angle).T
        u, v = np.rint(p[:, :2]+o.anchor).astype(int).T
        good = (u>=0) & (v>=0) & (u<o.canvas_size) & (v<o.canvas_size)
        x, y = u.clip(0, o.canvas_size-1), v.clip(0, o.canvas_size-1)
        z = np.full((o.canvas_size, o.canvas_size), -1.e6)
        np.maximum.at(z, (y, x), p[:, 2])
        pixels = np.asarray(ref.frame(d, phase))[y, x]
        ids = good & (p[:, 2] >= z[y, x]-1.5) & (pixels[:, 3]>127)
        rgb[ids] += pixels[ids, :3]
        count[ids] += 1
    rgb = rgb/count.clip(1)
    material = []
    for part in rig.parts:
        atlas = rig.images[part.mat]
        u, v = np.rint(part.uv[part.ids].clip(0,1)*(np.array(atlas.shape[1::-1])-1)).astype(int).T
        material.append(atlas[v, u].astype('f'))
    def features(col):
        lum = col.mean(1, keepdims=True)
        return (col-.68*lum)*.21
    return features(np.vstack(material)), features(rgb)
