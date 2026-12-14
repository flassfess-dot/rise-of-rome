"""Independent audit of thin silhouette regions in two reloaded GLBs."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi

from night_hull import native
from night_review import playback, pairs
from night_worker import save, sha, throttle
from refine_source import ASSETS, ROOT, PixelCentre, discover, output_folder


def thin_region(mask,width=7):
    """Retain narrow protrusions and detached details beyond the dilated core."""
    core=ndi.minimum_filter(mask,size=width,mode="constant")
    return mask & ~ndi.maximum_filter(core,size=width*2-1,mode="constant")


def audit(version,name):
    folder=output_folder(version,name)
    report=json.loads((folder/"report.json").read_bytes())
    original=Path(report["baseline"])/"walk.glb"
    current=folder/"walk.glb"
    if sha(original)!=report["previous_hash"] or sha(current)!=report["hashes"]["walk.glb"]:
        raise RuntimeError("GLB changed")
    seq=PixelCentre(discover(ASSETS)[name])
    if json.loads(json.dumps(seq.manifest()))!=report["registration"]:
        raise RuntimeError("Use the registration code from this experiment")
    lib=native(ROOT)
    data=[playback(k) for k in (original,current)]
    scores=[]
    for d in range(32):
        left,right=[pairs(lib,seq,model,report["angle"],d) for model in data]
        for p,((src,x),(_,y)) in enumerate(zip(left,right)):
            mask,a,b=[np.asarray(z.getchannel("A"))>127 for z in (src,x,y)]
            area=thin_region(mask)
            scores.append([d,p,int(area.sum()),int((area&a).sum()),int((area&b).sum())])
    if len(scores)!=32*seq.period:raise ValueError("Incomplete review")
    rows=np.asarray(scores)
    count,a,b=rows[:,2:].sum(0)
    worst=rows[np.argmax(rows[:,2]-rows[:,4])]
    summary=dict(unit=name,version=version,frames=len(scores),pixels=int(count),
                 before=float(a/count) if count else None,after=float(b/count) if count else None,
                 worst=worst.tolist())
    print(summary,flush=True)
    save(folder/"thin-region.json",dict(summary=summary,width=7,
         axes=["direction","phase","thin","hits_before","hits_after"],scores=scores))


if __name__=="__main__":
    throttle(2)
    parser=argparse.ArgumentParser()
    parser.add_argument("cases",nargs="+",help="version/unit")
    for case in parser.parse_args().cases:
        audit(*case.split("/"))