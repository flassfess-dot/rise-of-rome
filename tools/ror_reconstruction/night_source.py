"""Discover playable walk sheets and register their frames by the original hotspot."""
from dataclasses import dataclass
from pathlib import Path
import re
import struct
import zlib

ASSETS = Path("D:/Games/Steam/steamapps/common/AoEDE/Assets")
TOOLS = Path("D:/Develop/Rise of Rome/.tools")
OUTPUT = TOOLS / "ror_reconstruction/nightly"
FAMILIES = {
    "foot": "Пехота", "workers": "Рабочие", "animals": "Животные",
    "mounted": "Всадники", "chariots": "Колесницы", "machines": "Механизмы",
    "pilots": "Ранее разобранные",
}


def family(name, animal):
    if name in ("villager_default", "priest", "lion"):
        return "pilots"
    if name.startswith("villager"):
        return "workers"
    if animal:
        return "animals"
    if "chariot" in name:
        return "chariots"
    if re.search("cavalry|scout|camel|horse|elephant", name):
        return "mounted"
    if name in ("artifact", "ballista", "catapult", "stone_thrower", "trireme"):
        return "machines"
    return "foot"


@dataclass(frozen=True)
class Unit:
    name: str
    group: str
    sheet: Path
    frames: int
    ms: float

    @property
    def palettes(self):
        folder = self.sheet.parents[1] / "Palettes"
        return folder / "01_units.pal", folder / "playercolor_blue.pal"


def graphic_record(path, records, search):
    """Case-fold names only. Numeric fields must come from the untouched binary."""
    key = (path.stem.lower()[:-2] + "<x#>").encode()
    offset = search.find(key)
    if offset < 0:
        return None
    return struct.unpack_from("<HHff", records, offset + len(key) + 25)


def discover(assets):
    records = zlib.decompress((assets.parent / "Data/empires.dat").read_bytes(), -15)
    search = records.lower()
    result = {}
    for p in sorted((assets / "SLP").glob("*_x4.SLP")):
        m = re.fullmatch(r"([au])_all_(.+)_(?:walk|trot)a{0,2}_x4", p.stem.lower())
        if not m:
            continue
        record = graphic_record(p, records, search)
        if record is None:
            continue
        n, views, _, seconds = record
        kind, name = m.groups()
        if views != 32 or not 1 <= n <= 120 or not 0 < seconds < 1 or name in result:
            raise ValueError(f"Check empires.dat record for {p.name}")
        result[name] = Unit(name, family(name, kind == "a"), p, n, round(seconds * 1000, 5))
    if not result:
        raise ValueError(f"No walk records matched in {assets}")
    return result


class Sequence:
    def __init__(self, unit):
        import lz4.block
        import numpy as np
        from orbit import Orbit
        from sprites import decode_frame, palette

        sheet = unit.sheet.read_bytes()
        if sheet[:4] == b"4.2P":
            size = struct.unpack_from("<I", sheet, 4)[0]
            sheet = lz4.block.decompress(sheet[8:], uncompressed_size=size)
        count = struct.unpack_from("<H", sheet, 4)[0]
        self.extra = count - 32 * unit.frames
        if sheet[:4] != b"4.0X" or self.extra < 0:
            raise ValueError(f"Unsupported sheet or missing frames ({count})")
        start = struct.unpack_from("<I", sheet, 16)[0]
        headers = range(start, start + 32 * 32 * unit.frames, 32)
        w, h, x, y = np.array([struct.unpack_from("<4i", sheet, i+16) for i in headers]).T
        radius = int(max(x.max(), (w-x).max())) + 5
        top, bottom = int(y.max()) + 5, int((h-y).max()) + 5
        side = max(2*radius, top+bottom)
        side += side % 2
        anchor = (side//2, (side-top-bottom)//2 + top)
        self.orbit = Orbit(unit.sheet.name, *(p.name for p in unit.palettes), 1, 32, unit.frames,
                           8, side, anchor, (-radius, -radius, -8), (radius, radius, top*1.35),
                           0, .011)
        pal = [palette(p) for p in unit.palettes]
        self.images = [decode_frame(sheet, i, *pal, 1) for i in headers]
        self.period, self.shift = unit.frames, 0
        self.register()

    def register(self):
        import numpy as np
        from PIL import Image
        # The last few frames can repeat the beginning. Match the entire tail in
        # all directions before treating it as padding, including colour.
        stamps = np.stack([np.asarray(self.frame(d, f).resize((48, 48), Image.Resampling.BOX))
                           for d in range(32) for f in range(self.period)])
        seq = stamps.reshape(32, self.period, -1, 4)
        self.repeat_error = 1.
        for n in range(self.period//2, self.period):
            error = float((seq[:, n:] != seq[:, :-n]).mean())
            if error < .00025:
                self.period, self.repeat_error = n, error
                break
        # All viable constant offsets are tested. The accumulated offset must
        # close on the last-to-first view. Resolve near ties in favour of zero.
        alpha = seq[:, :self.period, :, 3].astype(np.float32)/255
        scores = {}
        for k in range(self.period):
            if k*32 % self.period:
                continue
            delta = alpha - np.roll(alpha, (-1, k), axis=(0, 1))
            idx = k if k <= self.period//2 else k-self.period
            scores[idx] = float((delta*delta).mean())
        self.offset_scores = scores
        best = min(scores, key=scores.get)
        if scores[best] < scores[0]*.985:
            self.shift = -best

    def frame(self, view, phase):
        from PIL import Image
        o = self.orbit
        idx = view*o.frames_per_direction + (phase + view*self.shift) % self.period
        im, x, y = self.images[idx]
        out = Image.new("RGBA", (o.canvas_size, o.canvas_size))
        out.paste(im, (o.anchor[0]-x, o.anchor[1]-y))
        return out

    def masks(self, phase):
        import numpy as np
        return np.stack([np.asarray(self.frame(d, phase).getchannel("A")) for d in range(32)])