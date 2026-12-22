"""State transitions and the audit trail. Every attempt has its own output directory."""
from collections import Counter
import json
import os
from pathlib import Path
import time

import numpy as np

from night_worker import sha
from strata_batch.sources import ACCEPTABLE, OUT, References, read
from strata_gate import assess
from strata_report import report

WORK = {'queued', 'running', 'retry'}
REASONS = {
    'single_view':'В исходнике один ракурс из необходимых 32',
    'layout':'Неполная или неоднозначная раскладка кадров по 32 направлениям',
    'auxiliary':'Вспомогательный слой оригинала',
    'format':'Не подтверждены формат или палитра',
    'unlisted':'Нет подтверждённой записи в данных игры'
}


def atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    data = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False)
    with tmp.open('w', encoding='utf-8') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    for i in range(10):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if i == 9:
                raise
            time.sleep(.15)


def initial(row):
    state = row['state']
    status = 'queued' if state in ACCEPTABLE else ('auxiliary' if state == 'auxiliary' else 'blocked')
    return dict(name=row['name'], action=row['action'], file=row['file'], id=row['id'],
                status=status, note=REASONS.get(state, ''), attempts=0, history=[])


def evidence(row):
    if row['original']:
        return {'walk':True}
    ref = References(row)
    samples = sorted({0, ref.period//4, ref.period//2, 3*ref.period//4, ref.period-1})
    widths, heights, change, area = [], [], [], []
    for d in (0, 4, 8, 12, 16, 20, 24, 28):
        first = None
        for p in samples:
            a = np.asarray(ref.frame(d, p))[:, :, 3] > 127
            y, x = np.where(a)
            if not len(x):
                raise ValueError('Empty view')
            widths.append(int(np.ptp(x)+1))
            heights.append(int(np.ptp(y)+1))
            area.append(len(x))
            if first is None:
                first = a
            else:
                change.append(float((a ^ first).sum()/(a | first).sum()))
    return dict(probe_phases=samples, probe_views=8, width=[min(widths), max(widths)],
                height=[min(heights), max(heights)], area=[min(area), max(area)],
                mean_change=round(float(np.mean(change)), 4) if change else 0.,
                max_change=round(max(change or [0.]), 4))


def verified_result(folder, row):
    result = read(folder/'result.json')
    if result['sha'] != sha(folder/'model.glb') or result['source'] != row['sha256']:
        raise ValueError('Result hash mismatch')
    scores = np.load(folder/'iou.npy', allow_pickle=False)
    checked = assess(scores.tolist(), result['frames'], result['checks'])
    if any(checked[k] != result[k] for k in checked):
        raise ValueError('Score or checks differ from export')
    if result['accepted'] and (not result['geometry_checked'] or not (folder/'geometry.json').is_file()
                               or row.get('unknown_timing') or not (folder/'khronos.json').is_file()):
        raise ValueError('Missing physical or timing verification')
    return result


def accept_attempt(job, result, profile, path, budget):
    fields = ('mean', 'minimum', 'worst', 'below_views', 'below_frames', 'failed', 'pairs', 'geometry_checked')
    summary = {k:result[k] for k in fields}
    if not result['geometry_checked']:
        summary['failed'] = [x for x in summary['failed'] if x not in ('topology','contacts')]
    job['history'].append(dict(profile=profile, **summary))
    job['attempts'] = len(job['history'])
    if result['accepted'] or 'mean' not in job or job['mean'] < result['mean']:
        job.update(summary, path=path, sha=result['sha'], best_profile=profile)
    if result['accepted']:
        job.update(status='accepted', note='Проверены GLB и промежуточные положения в Blender')
        return
    failed = list(job['failed'])
    if not job['geometry_checked']:
        failed = [v for v in failed if v not in ('topology', 'contacts')]
    reasons = ['Совпадение ниже 95%'] if job['mean'] < .95 else []
    if failed:
        reasons.append('Не пройдены ' + ', '.join(failed))
    if not job['geometry_checked']:
        reasons.append('Проверка геометрии отложена')
    remaining = job['attempts'] < budget
    if 'timing' in failed and job.get('unknown_timing'):
        remaining = False
        reasons.append('Нет достоверной длительности кадра')
    job.update(note='. '.join(reasons), status='retry' if remaining else
               ('below' if job['mean'] < .95 else 'rejected'))


def snapshot(jobs, status, active=None):
    rows = list(jobs.values())
    counts = dict(Counter(x['status'] for x in rows))
    total = sum(r['status'] != 'auxiliary' for r in rows)
    stats = dict(status=status, time=time.strftime('%Y-%m-%d %H:%M:%S'), pid=os.getpid(), active=active,
                 files=len(rows), animations=total, counts=counts,
                 complete=bool(total and counts.get('accepted', 0) == total),
                 decisions=sum(len(r.get('decisions', [])) for r in rows))
    atomic(OUT/'queue.json', jobs)
    atomic(OUT/'index.html', report(rows))
    atomic(OUT/'status.json', stats)
    return stats


def restore(rows):
    jobs = read(OUT/'queue.json') if (OUT/'queue.json').is_file() else {}
    if jobs and set(jobs) != {r['id'] for r in rows}:
        raise ValueError('Inventory changed. Keep the existing batch isolated.')
    for row in rows:
        key = row['id']
        job = jobs.setdefault(key, initial(row))
        if job['status'] == 'blocked' and row['state'] in ACCEPTABLE:
            job = jobs[key] = initial(row)
        if job['status'] == 'running':
            job.update(status='retry' if job['attempts'] else 'queued', note='Возобновление после прерывания')
        if row.get('unknown_timing'):
            job['unknown_timing'] = True
        if 'path' in job:
            folder = (OUT/job['path']).parent
            try:
                result = verified_result(folder, row)
                if job['sha'] != result['sha'] or (job['status'] == 'accepted') != result['accepted']:
                    raise ValueError('Stale checkpoint')
            except (OSError, KeyError, ValueError):
                jobs[key] = initial(row)
                jobs[key]['note'] = 'Контрольная сумма изменилась. Требуется повтор'
    return jobs
