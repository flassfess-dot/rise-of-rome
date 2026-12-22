"""Join the full unit inventory with the latest signed-off mesh revisions."""
from __future__ import annotations

import json
from pathlib import Path
import re
import struct
import zlib

import numpy as np
from PIL import Image

from night_source import Unit, family
from night_worker import sha
from orbit import Orbit
from refine_actions import Clip, PATTERN, LOOP, ONCE, metadata, resolve, scan, status, unpack
from refine_source import ASSETS, ROOT, PixelCentre, discover

BASE = ROOT / 'experiments'
OUT = BASE / 'strata_all_v1'
ACCEPTABLE = {'registered', 'align'}


def read(p):
    return json.loads(p.read_bytes())


def baseline(db):
    review = BASE / 'textures_v1530' / 'review'
    roster = read(review / 'report.json')['rows']
    if sorted(x['code'] for x in roster) != sorted(db):
        raise ValueError('Unit roster and base models differ')
    overlays = {x['unit']: BASE / 'parts_v1537' / x['unit']
                for x in read(BASE / 'parts_v1537' / 'summary.json')}
    overlays['longsword'] = BASE / 'shield_v1536' / 'longsword'
    for name in ('chariot', 'scythed_chariot'):
        overlays[name] = BASE / 'melee_v1538' / name / 'final'
    result = {}
    for entry in roster:
        n = entry['code']
        folder = review / 'models' / n
        digest = entry['sha']
        if n in overlays:
            folder = overlays[n]
            qa = read(folder / 'quality.json')
            if qa['source'] != digest:
                raise ValueError('Revision conflict for ' + n)
            digest = qa['target']
        result[n] = dict(model=str(folder / entry['filename']), model_sha=digest)
    return result


def extra_sheet(path, records, search):
    key = path.stem.lower()[6:-3]
    m = PATTERN.fullmatch(path.stem.lower())
    if m:
        _, name, action, _, _ = m.groups()
    else:
        name = key.removesuffix('_shadow').removesuffix('_reflection').removesuffix('_mirror')
        action = 'fly' if name in ('hawk', 'eagle') else 'idle'
        if name.startswith('ship_destruction'):
            action = 'death'
        if name in ('fish', 'whale'):
            action = 'swim'
    meta = metadata(path, records, search)
    n, v, ms = meta or (None, None, None)
    if not m and n and n > 1 and action == 'idle':
        action = 'motion'
    try:
        data, base, count = unpack(path)
        flags = sorted({struct.unpack_from('<I', data, base + i*32 + 12)[0] for i in range(count)})
        ok = bool(flags) and all(f >> 16 == 1 and f & 7 != 7 for f in flags)
        state = status(action, meta, count, ok)
    except ValueError:
        count, state = 0, 'format'
    if key.endswith(('_reflection', '_mirror', '_shadow')):
        state = 'auxiliary'
    if v == 1:
        state = 'single_view'
    mode = ('static' if n == 1 else 'one_shot' if action in ONCE else
            'loop' if action in LOOP or action == 'fly' else 'event')
    return dict(name=name, action=action, file=path.name, group=family(name, path.stem.lower().startswith('a_')),
                state=state, sha256=sha(path), frames=n, views=v, ms=ms, mode=mode, count=count)


def recover(rows):
    """Recognize reissued sheets and palette variants. Unknown timing never earns a pass."""
    from sprites import decode_frame, palette
    import lz4.block
    known = {r['sha256']:r for r in rows if r['state'] in ACCEPTABLE}
    for r in rows:
        if r['state'] in ACCEPTABLE or r['state'] in ('single_view', 'auxiliary'):
            continue
        r['initial_state'] = r['state']
        same = known.get(r['sha256'])
        if same and same['action'] == r['action']:
            for key in ('state', 'count', 'frames', 'views', 'mode', 'ms'):
                r[key] = same[key]
            r['timing_copy'] = same['file']
            continue
        path = ASSETS / 'SLP' / r['file']
        blob = path.read_bytes()
        if sha(path) != r['sha256']:
            raise ValueError('Source file changed: ' + path.name)
        if blob[:4] == b'4.2P':
            blob = lz4.block.decompress(blob[8:], uncompressed_size=struct.unpack_from('<I', blob, 4)[0])
        if blob[:4] not in (b'3.0\0', b'4.0X', b'4.1X'):
            continue
        n = struct.unpack_from('<H', blob, 4)[0]
        base = 32 if blob[:3] == b'3.0' else struct.unpack_from('<I', blob, 16)[0]
        if n < 32 or base < 32 or base+32*n > len(blob):
            continue
        flags = {struct.unpack_from('<I', blob, base+32*j+12)[0] for j in range(n)}
        if len(flags) != 1:
            continue
        flag = next(iter(flags))
        pid = flag >> 16
        pals = list((ASSETS / 'Palettes').glob(f'{pid:02}_*.pal'))
        if flag & 7 == 7 or len(pals) != 1:
            continue
        pal = palette(pals[0]), palette(ASSETS/'Palettes'/'playercolor_blue.pal')
        def frame(j):
            im, x, y = decode_frame(blob, base+32*j, *pal, pid)
            return im.size, x, y, im.tobytes()
        keep = list(range(n))
        if r['frames'] == 1 and n in (33, 64):
            # Handle only exact repeats, without throwing away a distinct view.
            stamps = [frame(j) for j in range(n)]
            if n == 33:
                # The DAT specifies one 32-direction pose. A closing frame can differ
                # in palette while repeating the actual shape at the same hotspot.
                def alpha(stamp):
                    (w, h), x, y, rgba = stamp
                    yy, xx = np.where(np.frombuffer(rgba, 'u1').reshape(h, w, 4)[:, :, 3] > 127)
                    return set(zip((xx-x).tolist(), (yy-y).tolist()))
                extra = alpha(stamps[32])
                masks = [alpha(s) for s in stamps[:32]]
                scores = sorted([(len(extra & a) / max(1, len(extra | a)), d)
                                 for d, a in enumerate(masks)], reverse=True)
                if scores[0][0] < .999 or scores[1][0] > .98:
                    continue
                keep = list(range(32))
                r['extra_pose'] = dict(index=32, duplicate_of=scores[0][1], iou=scores[0][0])
            elif n == 64 and stamps[:32] == stamps[32:]:
                keep = list(range(32))
            elif n == 64 and stamps[::2] == stamps[1::2]:
                keep = list(range(0, 64, 2))
            else:
                continue
        if len(keep) % 32 or (r['frames'] and r['frames']*32 != len(keep)):
            continue
        frames = len(keep)//32
        if not 1 <= frames <= 300:
            continue
        if not r['ms'] and frames > 1:
            r['unknown_timing'] = True
        r.update(count=n, frames=frames, views=32, state='registered',
                 indexed=dict(base=base, palette=pals[0].name, pid=pid, stride=keep[1]-keep[0]))
        if frames == 1:
            r['mode'] = 'static'


class Indexed:
    def __init__(self, path, row):
        from sprites import palette
        import lz4.block
        desc = row['indexed']
        data = path.read_bytes()
        if data[:4] == b'4.2P':
            data = lz4.block.decompress(data[8:], uncompressed_size=struct.unpack_from('<I', data, 4)[0])
        self.data, self.base, self.pid = data, desc['base'], desc['pid']
        self.period = row['frames']
        self.mapping = np.arange(32*self.period).reshape(32, -1) * desc['stride']
        self.pal = palette(ASSETS/'Palettes'/desc['palette']), palette(ASSETS/'Palettes'/'playercolor_blue.pal')

    def crop(self, d, k, origin, size):
        from sprites import decode_frame
        im, x, y = decode_frame(self.data, self.base+32*int(self.mapping[d, k]), *self.pal, self.pid)
        out = Image.new('RGBA', size)
        out.paste(im, (-origin[0]-x, -origin[1]-y))
        return out


def inventory():
    db = discover(ASSETS)
    models = baseline(db)
    paths = sorted(p for p in (ASSETS / 'SLP').glob('*_x4.SLP')
                   if p.name.lower().startswith(('u_', 'a_')))
    catalog = BASE / 'actions_v910' / 'actions' / 'catalog.json'
    dat = ASSETS.parent / 'Data' / 'empires.dat'
    cached = read(catalog) if catalog.is_file() else {}
    rows = cached.get('files', [])
    if (cached.get('data') != sha(dat) or sorted(x['file'] for x in rows) !=
            sorted(p.name for p in paths if resolve(p.stem, db))):
        rows = scan()
    known = {x['file'] for x in rows}
    records = zlib.decompress(dat.read_bytes(), -15)
    search = records.lower()
    rows.extend(extra_sheet(p, records, search) for p in paths if p.name not in known)
    assert sorted(x['file'] for x in rows) == sorted(p.name for p in paths)
    recover(rows)
    for r in rows:
        n = r['name']
        if not re.fullmatch('[a-zA-Z0-9_]+', Path(r['file']).stem):
            raise ValueError('Unexpected identifier in inventory')
        r['id'] = Path(r['file']).stem.lower()
        r['original'] = n in db and db[n].sheet.name == r['file']
        if n in models:
            r.update(models[n])
        # Villagers without a dedicated walking recording share the verified body.
        # Keep the original action label and classify this as a transfer.
        elif n.startswith('villager_'):
            r.update(models['villager_default'], transfer='villager_default')
        if r['state'] in ACCEPTABLE:
            r['check_ms'] = r['ms'] or (1000. if r['frames'] == 1 else 33.33333)
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate recording')
    return rows


class References:
    """Registered x4 pixel centres. No frame-by-frame camera adjustments."""
    def __init__(self, row):
        path = ASSETS / 'SLP' / row['file']
        if sha(path) != row['sha256']:
            raise ValueError('Changed source recording ' + path.name)
        self.unit = unit = Unit(row['name'], row['group'], path, row['frames'], row['check_ms'])
        self.angle = 31 if row['name'] == 'priest' else 30
        if row['original']:
            self.base = PixelCentre(unit)
            self.period = self.base.period
            self.orbit = self.base.orbit
            self.frame = self.base.frame
            self.indices = self.base.index
            self.shift = self.base.shift
        else:
            c = self.base = Indexed(path, row) if 'indexed' in row else Clip(row, unit)
            self.period = c.period
            self.shift = 0
            self.indices = c.mapping
            bounds = [struct.unpack_from('<4i', c.data, c.base + 32*int(i) + 16)
                      for i in c.mapping.ravel()]
            w, h, x, y = np.array(bounds).T
            radius = int(max(x.max(), (w-x).max())) + 12
            top, bottom = int(y.max())+12, int((h-y).max())+12
            side = max(2*radius, top+bottom)
            side += side % 2
            anchor = (side//2-.5, (side-top-bottom)//2 + top-.5)
            self.orbit = Orbit(path.name, *(p.name for p in unit.palettes), 1, 32, c.period, 8,
                               side, anchor, (-radius, -radius, -8), (radius, radius, top*1.35), 0, .011)
        self.omitted = np.setdiff1d(np.arange(row['count']), self.indices).tolist()
        if self.indices.shape != (32, self.period) or np.unique(self.indices).size != self.indices.size:
            raise ValueError('Frame registration mismatch')
        self.original_count = row['count']

    def frame(self, d, k):
        o = self.orbit
        return self.base.crop(d, k, tuple(-int(a+.5) for a in o.anchor), (o.canvas_size, o.canvas_size))

    def masks(self, k):
        return np.stack([np.asarray(self.frame(d, k).getchannel('A')) for d in range(32)])

    def registration(self):
        return dict(indices=self.indices.tolist(), omitted=self.omitted, shift=int(self.shift),
                    phases=self.period, views=32, angle=self.angle, raw=self.original_count,
                    anchor=self.orbit.anchor, size=self.orbit.canvas_size)
