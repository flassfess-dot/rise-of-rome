"""Only transport: the authenticated local Swift router from the Strata pair skill."""
from concurrent.futures import ThreadPoolExecutor
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import time

from strata_batch.fit import PROFILES
from strata_planner import choose


def client():
    path = Path.home()/'.codex/skills/strata-pair/scripts/local.py'
    spec = spec_from_file_location('_strata_local', path)
    api = module_from_spec(spec)
    spec.loader.exec_module(api)
    api.ensure()
    return api


def local_send(messages):
    api = client()
    # The installed team preset is 2 x 65536. Limit output to 4096 even on a long request.
    model = api.MODEL.removesuffix('-wide') + '-team'
    response = api.post('/v1/chat/completions',
                        dict(model=model, messages=messages, stream=False, max_tokens=4096,
                             reasoning_effort='high', temperature=.12))
    item, = response['choices']
    if item.get('finish_reason') != 'stop':
        raise ValueError('Incomplete local model reply')
    return item['message'], response.get('usage', {})


def release():
    api = client()
    for _ in range(120):
        state = api.post('/local/status')
        if not state['active'] and not state['queued']:
            if state['mode'] is None:
                return
            after = api.post('/local/release')
            if after['mode'] is None:
                return
        time.sleep(5)
    raise RuntimeError('GPU is busy with other local inference')


def options(row, history):
    if row['action']=='decay':
        names = ['settle','drape','surface']
    elif row['action']=='death':
        names = ['collapse','tumble','landing','fall_track']
    elif row['action']=='attack':
        names = ['strike','swing','lunge','recover']
    elif row['original']:
        names = ['precision', 'detail', 'guard']
    else:
        names = ['neutral', 'rigid', 'track', 'reach', 'guard']
        if row['frames'] == 1:
            names.insert(0, 'anchor')
        if any('mean' in h for h in history):
            names += ['detail', 'precision']
    return [n for n in names if not any(h['profile'] == n for h in history)]


def diagnostics(h):
    if h.get('geometry_checked') is not False:
        return h
    # Gate values default to false until Blender has actually run. They are not measurements.
    measured = [x for x in h.get('failed', []) if x not in ('contacts','topology')]
    return dict(h, failed=measured, geometry='not tested, below target IoU')


def propose(job):
    row, h, stats = job
    names = options(row, h)
    if not names:
        raise ValueError('No untried profile')
    summary = dict(assignment='Select a 3D skinned animation solver. Preserve texture and body parts. '
                   'Goal mean IoU >= 0.95 across all 32 views and phases with no mesh crossings. '
                   'Fallen poses must use the final death key. Attacks must preserve hands, equipment and wind-up. '
                   'Each retry gets the actual exported GLB scores. Reason in one short Russian sentence.',
                   unit=row['name'], action=row['action'], family=row['group'], mode=row['mode'],
                   phases=row['frames'], captures=row['count'], timing_ms=row['ms'], source_walk=row['original'],
                   evidence=stats, previous=[diagnostics(x) for x in h[-6:]], profiles={k:PROFILES[k].purpose for k in names})
    reply = choose(summary, names, critic=bool(h), send=local_send)
    reply['role'] = 'critic' if h else 'planner'
    reply['source'] = 'strata-local-team'
    return reply


def plan_batch(jobs):
    # The only data crossing the local API are statistics, names and the allowlisted tools.
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {j[0]['id']:pool.submit(propose, j) for j in jobs}
        for key, future in futures.items():
            try:
                yield key, future.result()
            except Exception as exc:
                # Do not log model output or stack traces containing credentials.
                yield key, {'failure':type(exc).__name__}
