"""Run one local reconstruction in a disposable process, without retaining CUDA allocations."""
import json
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from night_worker import sha
from strata_batch.sources import OUT, ROOT, References, read
from strata_batch.rig import Rig
from strata_batch.fit import solve
from strata_batch.verify import verify


def log(text):
    print(text, flush=True)


def seed_for(row, ref):
    if 'model' in row:
        path = Path(row['model'])
        if sha(path) != row['model_sha']:
            raise ValueError('Input model digest changed')
        return path
    from night_hull import native, reconstruct
    from night_fit import fit
    # Boats and flying animals lack a walk model. Share their reconstructed skin across actions.
    root = OUT/'seeds'/row['name']
    root.mkdir(exist_ok=True, parents=True)
    path = root/'seed.glb'
    manifest = root/'seed.json'
    if path.is_file() and manifest.is_file():
        meta = read(manifest)
        if sha(path) != meta['sha']:
            raise ValueError('Invalid cached seed')
        ref.angle = meta['angle']
        return path
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        clouds, meta = reconstruct(native(ROOT), ref, folder, log)
        fit(ref.unit, folder, clouds, meta, ref.orbit.meters_per_pixel, log)
        (folder/'walk.glb').replace(path)
        ref.angle = int(meta['angle'])
        manifest.write_text(json.dumps(dict(sha=sha(path), angle=ref.angle, source=row['sha256'])))
    return path


def process(row, plan, out):
    ref = References(row)
    path = seed_for(row, ref)
    (out/'registration.json').write_text(json.dumps(ref.registration()))
    rig = Rig(path)
    profile = plan['profile']
    log(f"{row['id']}  {profile}  32 x {ref.period}")
    target = out/'model.glb'
    expected = None
    if row['action'] in ('attack','death','decay') and profile != 'terminal':
        from strata_batch.events import event_motion
        from strata_batch.planner import options
        from strata_batch.adapt import bounded
        if profile not in options(row, []):
            raise ValueError('Invalid event solver')
        if 'controls' in plan:
            bounded(plan['controls'])
        src, expected, frames = event_motion(rig, ref, profile, row, log, plan, out)
        src.retarget(target, expected, frames, row)
    elif profile == 'terminal':
        from strata_batch.links import terminal, freeze
        source, expected, frames = terminal(row, ref, plan['death'], rig, out)
        freeze(source, frames[0], row, target)
    elif profile == 'replay':
        if not row['original']:
            raise ValueError('Not the source walk')
        shutil.copyfile(path, target)
    else:
        warm = None
        if plan.get('warm'):
            previous = (OUT/plan['warm']).resolve()
            if not previous.is_relative_to((OUT/'jobs'/row['id']).resolve()) or sha(previous) != plan['warm_sha']:
                raise ValueError('Invalid checkpoint')
            warm = Rig(previous)
        from strata_batch.adapt import bounded
        params = bounded(plan['controls']) if 'controls' in plan else None
        src, expected, frames = solve(rig, ref, profile, row, log, warm, params)
        src.retarget(target, expected, frames, row)
    result = verify(row, ref, out, rig, expected)
    log(f"mean={result['mean']:.8f} accepted={result['accepted']}")


if __name__ == '__main__':
    folder = Path(sys.argv[1]).resolve()
    if not folder.is_relative_to((OUT/'jobs').resolve()):
        raise ValueError('Unknown job directory')
    spec = read(folder/'task.json')
    process(spec['recording'], spec['plan'], folder)
