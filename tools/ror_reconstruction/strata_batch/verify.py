"""Score only a reopened GLB, using the original CPU renderer independently of the optimizer."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw

from audit_export import validate
from night_hull import native, render
from night_worker import BLENDER, VALIDATOR, sha
from refine_source import ROOT
from strata_gate import assess
from strata_batch.rig import Rig
from strata_batch.sources import read

HERE = Path(__file__).resolve().parent


def score(rig, ref, out):
    xyz, faces, uv, rgb = rig.render_data()
    lib = native(ROOT)
    o = ref.orbit
    if len(xyz) != ref.period:
        raise ValueError('Missing phases in output')

    def raster(d, p):
        v = (xyz[p] / o.meters_per_pixel) @ o.basis(d, ref.angle).T
        v[:, :2] += o.anchor
        return render(lib, v, faces, uv, rgb, o.canvas_size)

    def evaluate(d):
        vals = []
        last, changed = None, False
        for p in range(ref.period):
            target = np.asarray(ref.frame(d, p))[:, :, 3] > 127
            source = raster(d, p)[:, :, 3] > 127
            if last is not None and np.count_nonzero(last ^ target) > .005 * max(1, target.sum()):
                changed = True
            last = target
            if not np.any(target):
                raise ValueError(f'Empty target direction {d} frame {p}')
            vals.append(float(np.count_nonzero(source & target) / np.count_nonzero(source | target)))
        return vals, changed

    with ThreadPoolExecutor(4) as pool:
        data = list(pool.map(evaluate, range(32)))
    values = np.asarray([a[0] for a in data])
    np.save(out/'iou.npy', values)
    worst = tuple(map(int, np.unravel_index(values.argmin(), values.shape)))
    s = o.canvas_size
    preview = Image.new('RGB', (4*s, 2*s+24), '#1b2028')
    brush = ImageDraw.Draw(preview)
    for i, d in enumerate([0, 8, 16, worst[0]]):
        k = worst[1]
        for j, im in enumerate([ref.frame(d, k), Image.fromarray(raster(d, k))]):
            preview.paste(im, (i*s, 24+j*s), im)
        brush.text((i*s+3, 5), f'D{d:02}  F{k+1:02}  {values[d,k]*100:.3f}%')
    preview.save(out/'worst.png')
    animated = np.max(np.ptp(xyz, axis=0)) > 1e-5 or not any(a[1] for a in data)
    return values, np.stack((xyz.min(1), xyz.max(1)), axis=1), bool(animated)


def verify(row, ref, out, seed, expected=None):
    path = out/'model.glb'
    rig = Rig(path)
    dt = row['check_ms']
    values, bounds, moving = score(rig, ref, out)
    error = float(np.max(np.linalg.norm(rig.poses()-expected, axis=-1))) if expected is not None else None
    clocks = np.arange(ref.period+1, dtype=float)*dt*.001
    timing = bool(np.allclose(rig.times, clocks, atol=1e-5, rtol=2e-6) and
                  (row['ms'] or ref.period == 1) and not row.get('unknown_timing'))
    same = (len(rig.parts) == len(seed.parts) and np.array_equal(rig.faces, seed.faces)
            and np.array_equal(rig.rest, seed.rest) and rig.tree['skins'] and
            len(rig.tables) == len(seed.tables) and all(
                all(np.array_equal(getattr(p, k), getattr(q, k)) for k in ('v', 'f', 'w', 'j', 'uv'))
                and np.array_equal(rig.images[p.mat], seed.images[q.mat])
                for p, q in zip(rig.parts, seed.parts)))
    issues = validate(path, VALIDATOR, out/'khronos.json')
    checks = dict(source=not row.get('unverified_layout', False),
                  export=not (issues['numErrors'] or issues['numWarnings']),
                  timing=timing, replay=moving and (error is None or error < 1.e-4),
                  rig=bool(same), topology=False, contacts=False)
    geometry_checked = False
    # Expensive Blender checks are mandatory for promotion. Screen out sub-threshold
    # candidates first. A screened-out clip can never show up as approved.
    pre = assess(values.tolist(), ref.period, checks)
    if pre['mean'] >= .95 and checks['export']:
        with (out/'blender.log').open('wb') as stream:
            subprocess.run([str(BLENDER), '--background', '--factory-startup', '--threads', '4',
                            '--python-exit-code', '1', '--python', str(HERE/'check_blender.py'), '--',
                            str(HERE.parent), str(out), str(ref.period), str(dt), row['mode']],
                           stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=3600)
        m = read(out/'geometry.json')
        geometry_checked = True
        checks.update(topology=bool(m['meshes']) and all(
            not (x['boundary_edges'] or x['edges_over_two_faces'] or x['rest_area_under_1e-12_m2'])
            for x in m['meshes']),
            contacts=not m['rest_pairs'] and len(m['hits']) == ref.period*2 and not any(m['hits']),
            replay=checks['replay'] and bool(np.allclose(bounds, m['bounds'], atol=1e-4, rtol=1e-5)),
            timing=checks['timing'] and m['end_error'] < 1e-4,
            rig=checks['rig'] and m['armatures'] > 0 and m['bones'] > 0)
    result = assess(values.tolist(), ref.period, checks)
    result.update(checks=checks, geometry_checked=geometry_checked, replay_error=error, sha=sha(path),
                  frames=ref.period, pairs=int(values.size), source=row['sha256'])
    (out/'result.json').write_text(json.dumps(result, indent=2))
    return result
