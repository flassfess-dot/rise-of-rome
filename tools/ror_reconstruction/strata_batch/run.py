"""Resume the local Strata queue. No Codex service, cloud fallback or generated commands."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'
os.environ['PYTHONIOENCODING'] = 'utf8'

from night_worker import sha
from strata_batch.sources import ASSETS, OUT, inventory, read
from strata_batch.state import WORK, accept_attempt, atomic, evidence, restore, snapshot, verified_result
from strata_batch.planner import diagnostics, options, plan_batch, release

CONTROL = OUT/'control.json'


def log(message):
    print(time.strftime('%Y-%m-%d %H:%M:%S'), message, flush=True)


@contextmanager
def locked():
    import msvcrt
    with (OUT/'queue.lock').open('a+b') as handle:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit('Queue already running')
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def paused():
    return CONTROL.exists() and read(CONTROL).get('pause', False)


def budget(row):
    # Each recording gets a first attempt before an expensive third pass on any single one.
    if row.get('unknown_timing'):
        return 1
    return 4 if row['original'] else 5


def rank(row, job):
    # Include real new movements immediately and use two known walks for end-to-end calibration.
    keys = ['u_all_artifact_idlea_x4', 'u_all_artifact_walka_x4', 'u_all_axeman_idlea_x4',
            'u_all_axeman_walka_x4', 'u_all_phalanx_walka_x4', 'u_all_scythed_chariot_walka_x4']
    key = row['id']
    if key in keys and job['attempts'] < 2:
        return (0, job['attempts'], keys.index(key), key)
    return (1, job['attempts'], 0 if row['original'] else 1 if row['action']=='idle' else
            4 if row.get('unknown_timing') else 2 if row['action'] not in ('death','decay') else 3, key)


def next_dir(key):
    root = OUT/'jobs'/key
    root.mkdir(exist_ok=True, parents=True)
    number = 1+max([int(p.name) for p in root.iterdir() if p.name.isdigit()] or [0])
    path = root/f'{number:03}'
    path.mkdir()
    return path


def ready_plan(row, job):
    if 'pending' in job:
        return True
    if row['original'] and not job['history']:
        job['pending'] = {'profile':'replay', 'source':'independent baseline audit'}
        return True
    return False


def plan(rows, jobs):
    todo = []
    for row in rows:
        job = jobs[row['id']]
        if ready_plan(row, job):
            continue
        if not options(row, job['history']):
            job.update(status='rejected', note='Проверены все доступные методы')
            continue
        if 'evidence' not in job:
            try:
                job['evidence'] = evidence(row)
            except Exception as exc:
                job.update(status='error', note='Чтение исходных кадров. '+str(exc)[:180])
                continue
        todo.append((row, job['history'], job['evidence']))
    if not todo:
        return
    log('Strata ' + ', '.join(j[0]['id'] for j in todo))
    snapshot(jobs, 'planning', [j[0]['id'] for j in todo])
    for key, decision in plan_batch(todo):
        job = jobs[key]
        if 'failure' in decision:
            job['misses'] = job.get('misses', 0)+1
            job['note'] = 'Повтор обращения к локальной Strata. ' + decision['failure']
            log(key+' '+job['note'])
            continue
        job['misses'] = 0
        if decision['profile'] in ('detail','precision') and 'path' in job:
            decision.update(warm=job['path'], warm_sha=job['sha'])
        if job.get('path'):
            from strata_batch.adapt import tune
            try:
                tune(job, decision)
            except Exception as exc:
                # A failed tuning request must not execute unchecked parameters.
                decision.pop('controls', None)
                decision['tuning_error'] = type(exc).__name__
        job['pending'] = decision
        job.setdefault('decisions', []).append(decision)
        log(key+' '+decision['role']+' '+decision['profile'])
        snapshot(jobs, 'planning', key)


def execute(row, jobs):
    key = row['id']
    job = jobs[key]
    plan = job['pending']
    out = None
    # A supervisor interruption after writing result.json must not invalidate finished work.
    if job.get('active_dir'):
        candidate = (OUT/job['active_dir']).resolve()
        if not candidate.is_relative_to((OUT/'jobs'/key).resolve()):
            raise ValueError('Unsafe checkpoint')
        if (candidate/'result.json').is_file():
            spec = read(candidate/'task.json')
            if spec == dict(recording=row, plan=plan):
                out = candidate
    recover = out is not None
    if not recover:
        out = next_dir(key)
        atomic(out/'task.json', dict(recording=row, plan=plan))
    job.update(status='running', active_dir=out.relative_to(OUT).as_posix(), note=plan.get('reason', 'Проверка GLB'))
    snapshot(jobs, 'running', key)
    log(key + ' ' + plan['profile'] + (' recovered' if recover else ' start'))
    try:
        if not recover:
            with (out/'run.log').open('wb') as stream:
                subprocess.run([sys.executable, '-B', '-u', str(HERE/'worker.py'), str(out)],
                               cwd=HERE.parent, stdout=stream, stderr=subprocess.STDOUT,
                               timeout=7200, check=True, creationflags=subprocess.CREATE_NO_WINDOW)
        result = verified_result(out, row)
        path = (out/'model.glb').relative_to(OUT).as_posix()
        accept_attempt(job, result, plan['profile'], path, budget(row))
        log(f"{key} {job['status']} {result['mean']:.6f} measured failures {diagnostics(result)['failed']}")
    except Exception as exc:
        problem = type(exc).__name__
        if (out/'run.log').is_file():
            tail = (out/'run.log').read_text(encoding='utf-8', errors='replace').strip().splitlines()
            if tail:
                problem += ' ' + tail[-1][:190]
        job['history'].append(dict(profile=plan['profile'], error=problem))
        job.update(status='retry' if len(job['history']) < budget(row) else 'error',
                   attempts=len(job['history']), note=problem)
        log(key+' '+problem)
    job.pop('pending', None)
    job.pop('active_dir', None)
    snapshot(jobs, 'running')


def run(limit, batch, retry):
    rows = inventory()
    manifest = OUT/'inventory.json'
    if manifest.exists() and read(manifest) != rows:
        old = {r['id']:r for r in read(manifest)}
        # A newly resolved blocked sheet has no exported attempt to invalidate.
        if set(old) != {r['id'] for r in rows} or any(
                old[r['id']] != r and (old[r['id']]['state'] != 'layout' or
                                       old[r['id']]['sha256'] != r['sha256'] or 'extra_pose' not in r)
                for r in rows):
            raise ValueError('Registration or model revisions changed. Preserve this run.')
    for row in rows:
        if sha(ASSETS/'SLP'/row['file']) != row['sha256']:
            raise ValueError('Changed recording '+row['file'])
    atomic(manifest, rows)
    jobs = restore(rows)
    if retry:
        for j in jobs.values():
            if j['status'] in ('error','below','rejected') and not j.get('unknown_timing'):
                j.setdefault('archive', []).append(j['history'])
                j.update(status='retry', attempts=0, history=[], misses=0)
    snapshot(jobs, 'starting')
    done, unavailable = 0, 0
    while not paused():
        pending = [row for row in rows if jobs[row['id']]['status'] in WORK]
        if not pending or (limit and done >= limit):
            state = snapshot(jobs, 'paused' if pending else 'review')
            log(str(state))
            return
        if shutil.disk_usage(OUT).free < 24*1024**3:
            snapshot(jobs, 'waiting_for_disk')
            log('D: reserve 24 GiB. Waiting for space.')
            time.sleep(120)
            continue
        pending.sort(key=lambda r: (0 if 'pending' in jobs[r['id']] else 1,
                                    jobs[r['id']].get('misses', 0), rank(r, jobs[r['id']])))
        group = pending[:min(batch, limit-done if limit else batch)]
        plan(group, jobs)
        ready = [r for r in group if 'pending' in jobs[r['id']]]
        if not ready:
            unavailable += 1
            snapshot(jobs, 'waiting_for_strata')
            time.sleep(min(300, 10*unavailable))
            continue
        if paused():
            break
        if any(jobs[r['id']]['pending']['profile'] != 'replay' for r in ready):
            try:
                release()
            except Exception as exc:
                log('GPU handoff: '+type(exc).__name__)
                snapshot(jobs, 'waiting_for_gpu')
                time.sleep(30)
                continue
        unavailable = 0
        for row in ready:
            if paused() or shutil.disk_usage(OUT).free < 24*1024**3:
                break
            execute(row, jobs)
            done += 1
    snapshot(jobs, 'paused')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run','status','pause','retry'])
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--batch', type=int, choices=range(1, 13), default=6)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    if args.action == 'status':
        print(read(OUT/'status.json') if (OUT/'status.json').is_file() else 'Not started')
        return
    if args.action == 'pause':
        atomic(CONTROL, dict(pause=True))
        print('Pause requested at next checkpoint')
        return
    with locked():
        atomic(CONTROL, dict(pause=False))
        run(args.limit, args.batch, args.action == 'retry')


if __name__ == '__main__':
    main()
