"""Calibrate camera on odd views, then carve the gait from 32 masks per phase."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import torch

from orbit import Orbit
from reconstruct_cycle import sha256, write_json
from shape import reconstruct_shape, score_elevation


def source(cycle, phase, view, large=False):
    return cycle/f"phases/{phase:02}"/("views_x4" if large else "views")/f"{view:02}.png"


def scores(cycle, orbit):
    def mask(i,d):
        with Image.open(source(cycle,i,d)) as img:
            return np.asarray(img.getchannel("A"))>127
    n = orbit.frames_per_direction
    masks = np.array([[mask(i,d) for d in range(32)] for i in range(n)])
    periodic = [float((masks[k:]!=masks[:-k]).mean()) for k in range(1,n)]
    transition = np.mean(np.roll(masks,1,0)!=masks,axis=(1,2,3))
    if min(periodic)<1.e-4 or transition[0] > 2*np.median(transition):
        raise ValueError(f"Check period and loop seam {periodic}, {transition}")
    d = np.arange(32)
    cal = {}
    for step in (0,-1,1):
        m = masks[(3-d*step)%n,d]
        sdf = np.array([ndi.distance_transform_edt(p)-ndi.distance_transform_edt(~p) for p in m],np.float32)
        dist = torch.from_numpy(sdf).cuda()
        trials = range(24,39,2) if step==0 else [30]
        result = {k:score_elevation(orbit,m,dist,k) for k in trials}
        if not step:
            best = max(result,key=result.get)
            for k in (best-1,best+1):
                result[k] = score_elevation(orbit,m,dist,k)
            elevation = max(result,key=result.get)
        cal[str(step)] = max(result.values())
        print(step,result,flush=True)
    if cal["0"]<.84 or cal["0"]!=max(cal.values()):
        raise ValueError("Check phase registration before carving")
    return elevation,cal,periodic,transition.tolist()


def align(cycle):
    raw = json.loads((cycle/"cycle-input.json").read_bytes())
    orbit = Orbit(**raw["preset"])
    angle, calibration, repeated, steps = scores(cycle,orbit)
    folder=cycle/"aligned"
    folder.mkdir(exist_ok=True)
    stats=[]
    for phase in range(orbit.frames_per_direction):
        v,f,_,quality = reconstruct_shape(orbit,cycle/f"phases/{phase:02}/views",
                                          raw['target_faces'],elevation=angle)
        dest = folder/f"{phase:02}.npz"
        np.savez(dest,v=v,f=f)
        stats.append(dict(iou=quality[angle],sha256=sha256(dest)))
        print(phase,round(quality[angle],4),np.round(v.min(0)),np.round(v.max(0)),flush=True)
    write_json(folder/"cycle.json",dict(frames=len(stats),directions=32,frame_ms=raw["frame_ms"],
               elevation=angle,shift=0,calibration=calibration,lag_mask_error=repeated,
               transition_error=steps,surfaces=stats,units="source pixels",
               raw_manifest_sha256=sha256(cycle/"cycle-input.json")))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cycle",type=Path)
    align(cli.parse_args().cycle)
