"""Register all rotations of Priest Walk to the actual gait, then reconstruct each surface."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from tempfile import TemporaryDirectory

from orbit import Orbit
from reconstruct_cycle import sha256, write_json
from shape import reconstruct_shape

PERIOD = 40
SHIFT = 5


def source_file(cycle, phase, view, large=False):
    index = (phase-view*SHIFT) % PERIOD
    return cycle/"phases"/f"{index:02}"/("views_x4" if large else "views")/f"{view:02}.png"


def save_pose(cycle, orbit, phase, shift, elevation):
    with TemporaryDirectory(dir=cycle) as tmp:
        folder = Path(tmp)
        for view in range(orbit.directions):
            file = cycle/"phases"/f"{(phase-view*shift)%PERIOD:02}"/"views"/f"{view:02}.png"
            (folder/file.name).write_bytes(file.read_bytes())
        return reconstruct_shape(orbit, folder, 36000, elevation=elevation)


def align(cycle):
    raw = json.loads((cycle/"cycle-input.json").read_bytes())
    orbit = Orbit(**raw["preset"])
    assert orbit.directions == 32 and orbit.frames_per_direction == 45
    errors = []
    for view in range(32):
        for i in range(5):
            a, b = [np.array(Image.open(cycle/f"phases/{k:02}/views/{view:02}.png"), float)
                    for k in (i, i+PERIOD)]
            errors.append(np.mean(abs(a-b)))
    if max(errors) > .1:
        raise ValueError("Check the 40-frame period against this sheet")
    folder = cycle/"aligned"
    folder.mkdir(exist_ok=True)
    stats = []
    elevation = None
    for phase in range(PERIOD):
        v, f, angle, scores = save_pose(cycle, orbit, phase, SHIFT, elevation)
        if phase == 0:
            baseline = {str(s): save_pose(cycle, orbit, 0, s, angle)[3][angle] for s in (0, -SHIFT)}
            baseline[str(SHIFT)] = scores[angle]
            if max(baseline, key=baseline.get) != str(SHIFT):
                raise ValueError("The assumptions about view order no longer hold")
        elevation = angle
        file = folder/f"{phase:02}.npz"
        np.savez(file, v=v*orbit.meters_per_pixel, f=f)
        stats.append({"phase": phase, "iou": scores[angle], "sha256": sha256(file)})
        print(phase, round(scores[angle], 4), flush=True)
    write_json(folder/"cycle.json", dict(frames=PERIOD, directions=orbit.directions,
               frame_ms=raw["frame_ms"], elevation=elevation, shift=SHIFT, repeat_max_mae=float(max(errors)),
               calibration=baseline, surfaces=stats, raw_manifest_sha256=sha256(cycle/"cycle-input.json")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cycle", type=Path)
    align(cli.parse_args().cycle)
