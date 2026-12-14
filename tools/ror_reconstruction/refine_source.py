"""Register all original x4 frames, including surplus frames inside direction blocks."""
from dataclasses import replace
import re
import struct
import json

import lz4.block
import numpy as np
from PIL import Image

from night_source import ASSETS, OUTPUT, Sequence, discover
from night_worker import save, sha
from sprites import decode_frame, palette

ROOT = OUTPUT.parent / "refinement"


def output_folder(version, name):
    if not all(re.fullmatch(r"[a-z0-9_]+",s) for s in (version,name)):
        raise ValueError("Expected simple version and unit identifiers")
    return ROOT/"experiments"/version/name


def split_blocks(delta, frames, views=32, skip=None):
    """Maximise changes between directions and trim the least changing neighbours.

    delta[i] measures the change from source frame i-1 to i. Index zero is unused.
    Each block has at least the nominal number of samples from empires.dat.
    """
    n = len(delta)
    surplus = n - frames*views
    if surplus < 0 or surplus > 2*views:
        raise ValueError(f"Unexpected surplus: {surplus}")
    states = {0: (0., [0])}
    for d in range(1, views+1):
        next_states = {}
        for start, (score, path) in states.items():
            for length in range(frames, frames + min(2, surplus) + 1):
                end = start + length
                if end > d*frames + surplus:
                    break
                new = score + (float(delta[end]) if end < n else 0)
                if end not in next_states or new > next_states[end][0]:
                    next_states[end] = new, path+[end]
        states = next_states
    bounds = states[n][1]
    result = []
    for a, b in zip(bounds, bounds[1:]):
        pairs = sorted(range(a+1, b), key=delta.__getitem__)[:b-a-frames]
        remove = set()
        for i in sorted(pairs):
            # Remove the member whose absence gives the smoother transition
            # between the remaining original neighbours, independent of the model.
            left = (skip is not None and i>a+1 and i+1<b and i-1 not in remove
                    and skip[i]+delta[i+1]<delta[i-1]+skip[i+1])
            remove.add(i-1 if left or i in remove else i)
        result.append([i for i in range(a, b) if i not in remove])
    return np.asarray(result, dtype=int), bounds


class Registered(Sequence):
    def __init__(self, unit):
        super().__init__(unit)
        self.unit = unit
        self.raw_count = len(self.images) + self.extra
        self.mapping = np.arange(len(self.images)).reshape(32, unit.frames)
        self.bounds = list(range(0, self.raw_count+1, unit.frames))
        if self.extra:
            self._include_surplus()
        grid = (np.arange(self.period)[None, :] + np.arange(32)[:, None]*self.shift) % self.period
        self.index = np.take_along_axis(self.mapping, grid, axis=1)
        if len(np.unique(self.index)) != self.index.size:
            raise ValueError("A source frame was used twice")

    def _include_surplus(self):
        blob = self.unit.sheet.read_bytes()
        if blob[:4] == b"4.2P":
            blob = lz4.block.decompress(blob[8:], uncompressed_size=struct.unpack_from("<I",blob,4)[0])
        base = struct.unpack_from("<I", blob, 16)[0]
        pal = [palette(p) for p in self.unit.palettes]
        raw = self.images + [decode_frame(blob, base+32*i, *pal, 1)
                             for i in range(len(self.images), self.raw_count)]
        # Keep the original hotspot. Only grow the canvas if a trailing frame needs it.
        o = self.orbit
        margin = max(0, max(max(x-o.anchor[0], y-o.anchor[1],
                                o.anchor[0]+im.width-x-o.canvas_size,
                                o.anchor[1]+im.height-y-o.canvas_size) for im,x,y in raw))
        if margin:
            self.orbit = replace(o, canvas_size=o.canvas_size+2*margin,
                                 anchor=(o.anchor[0]+margin, o.anchor[1]+margin))
        delta, skip = np.zeros(len(raw)), np.zeros(len(raw))
        prev, older = None, None
        for i, (im,x,y) in enumerate(raw):
            tile = Image.new("RGBA", (self.orbit.canvas_size,)*2)
            tile.paste(im, (self.orbit.anchor[0]-x,self.orbit.anchor[1]-y))
            stamp = np.asarray(tile.resize((82,82), Image.Resampling.BOX), dtype=np.int16)
            if prev is not None:
                delta[i] = np.abs(stamp-prev).mean()
            if older is not None:
                skip[i] = np.abs(stamp-older).mean()
            older, prev = prev, stamp
        self.mapping, self.bounds = split_blocks(delta, self.unit.frames, skip=skip)
        self.images = [raw[k] for k in self.mapping.ravel()]
        self.period, self.shift = self.unit.frames, 0
        self.register()

    def manifest(self):
        return dict(sheet=self.unit.sheet.name, sha256=sha(self.unit.sheet), raw_frames=self.raw_count,
                    views=32, period=self.period, shift=self.shift, bounds=self.bounds,
                    indices=self.index.tolist(), omitted=np.setdiff1d(np.arange(self.raw_count),self.index).tolist(),
                    anchor=self.orbit.anchor, size=self.orbit.canvas_size)


class PixelCentre(Registered):
    """The hotspot is a grid boundary. Raster indices denote pixel centres."""
    def __init__(self, unit):
        super().__init__(unit)
        self.orbit = replace(self.orbit, anchor=tuple(float(x)-.5 for x in self.orbit.anchor))

    def frame(self, view, phase):
        # Original pasted pixels are never resampled or shifted.
        o = self.orbit
        idx = view*o.frames_per_direction+(phase+view*self.shift)%self.period
        im, x, y = self.images[idx]
        out = Image.new("RGBA", (o.canvas_size, o.canvas_size))
        out.paste(im, (int(o.anchor[0]+.5)-x, int(o.anchor[1]+.5)-y))
        return out


def heldout(seq, lib, step, angle):
    """Build from 16 even directions, test only on the other 16, never fit them."""
    from night_hull import carve, render
    from scipy.ndimage import gaussian_filter
    from skimage.measure import marching_cubes
    o = seq.orbit
    rgb = np.zeros((2,2,3), np.uint8)
    rows = []
    for p in range(seq.period):
        masks = seq.masks(p)
        vol, off = carve(lib, o, masks, angle, step, True)
        v, f, _, _ = marching_cubes(gaussian_filter(vol.astype(np.float32), .85), .45, allow_degenerate=False)
        v = v[:, ::-1]*step+off
        uv = np.zeros((len(v),2), np.float32)
        f = np.ascontiguousarray(f, np.int32)
        for d in range(1,32,2):
            xyz = v @ o.basis(d, angle).T
            xyz[:, :2] += o.anchor
            a = masks[d] > 127
            b = render(lib, xyz, f, uv, rgb, o.canvas_size)[:, :, 3] > 0
            lo,hi = np.where(a)[0][[0,-1]]
            cut = round(lo+(hi-lo)*2/3)
            rows.append([float((a&b).sum()/max(1,(a|b).sum())),
                         float((a[cut:]&b[cut:]).sum()/max(1,(a[cut:]|b[cut:]).sum()))])
    return dict(mean=np.mean(rows, axis=0).tolist(), worst=np.min(rows,axis=0).tolist(),
                samples=len(rows), by_phase=np.asarray(rows).reshape(seq.period,16,2).tolist())


if __name__ == "__main__":
    from night_worker import throttle
    from night_hull import native
    throttle(2)
    ROOT.mkdir(exist_ok=True,parents=True)
    lib = native(ROOT)
    units = discover(ASSETS)
    for name in ("shortsword","elephant_archer"):
        prev = OUTPUT/"runs"/name
        old = prev/json.loads((prev/"latest.json").read_bytes())["run"]
        stats = json.loads((old/"report.json").read_bytes())["stats"]
        report = {}
        for method, cls in (("fixed",Sequence),("registered",Registered)):
            s = cls(units[name])
            if method == "registered":
                report["mapping"] = s.manifest()
            report[method] = heldout(s, lib, stats["voxel_px"], stats["angle"])
            print(name,method,report[method]["mean"],flush=True)
            del s
        save(ROOT/(name+"-alignment-v9.json"), report)