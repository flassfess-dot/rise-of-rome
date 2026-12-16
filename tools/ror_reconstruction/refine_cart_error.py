"""Show asymmetric silhouette errors and which visible object contributes each excess pixel."""
import json

import numpy as np
from PIL import Image

from night_hull import native,render
from night_review import playback
from night_worker import save,sha
from refine_source import ROOT


def survey(seq,src,dest,phase,output=None):
    lib=native(ROOT)
    record=json.loads((dest/"parts.json").read_bytes())
    if record["source"]!=sha(src/"walk.glb") or record["output"]!=sha(dest/"assembly.glb"):
        raise ValueError("Check assembly identity")
    scores=np.asarray(json.loads((src/"scores.json").read_bytes())["values"])[:,:,1,0]
    points,f,_,_,_=playback(src/"walk.glb")
    with np.load(dest/"groups.npz") as pack:
        labels=pack["group"][pack["weld"]]
    parts=[p["name"] for p in record["parts"]]
    if np.any(labels[f]!=labels[f[:,:1]]) or len(parts)>30:raise ValueError("Shared triangle")
    # Use a constant colour for every triangle in one object. Keep the
    # depth test and all projected coordinates identical to the scorer.
    uv=np.ascontiguousarray(np.column_stack([(labels+1)*8/255,np.zeros(len(labels))]),np.float32)
    palette=np.zeros((256,256,3),np.uint8)
    palette[:,:,0]=np.arange(256,dtype=np.uint8)[None]
    o=seq.orbit
    size=432
    border=(o.canvas_size-size)//2
    table=Image.new("RGB",(8*size,4*size),"#121c27")
    rows=[]
    total=np.zeros(len(parts),dtype=np.int64)
    missed=0
    for d in range(32):
        basis=o.basis(d,30)
        excess=np.zeros(len(parts),dtype=np.int64)
        visible=np.zeros(len(parts),dtype=np.int64)
        missing=0
        for p,xyz in enumerate(points):
            frame=np.asarray(seq.frame(d,p))
            q=(xyz/o.meters_per_pixel)@basis.T
            q[:,:2]+=o.anchor
            out=render(lib,q,f,uv,palette,o.canvas_size)
            truth,model=frame[:,:,3]>127,out[:,:,3]>127
            score=float(np.count_nonzero(truth&model)/np.count_nonzero(truth|model))
            if abs(score-scores[d,p])>1.e-8:raise ValueError(f"Different projection at {d}/{p}")
            lost=truth&~model
            extra=model&~truth
            missing+=np.count_nonzero(lost)
            ids=(out[:,:,0].astype(np.int32)+4)//8-1
            if np.any(ids[model]<0) or np.any(ids[model]>=len(parts)):raise ValueError("Unexpected surface")
            excess+=np.bincount(ids[extra],minlength=len(parts))
            visible+=np.bincount(ids[model],minlength=len(parts))
            if p==phase:
                image=np.full((*truth.shape,3),[18,28,39],np.uint8)
                overlap=truth&model
                image[overlap]=np.clip(28.+.47*frame[overlap,:3],0,255).astype(np.uint8)
                image[lost]=[255,183,76]
                image[extra]=[75,218,241]
                crop=Image.fromarray(image[border:border+size,border:border+size])
                table.paste(crop,(d%8*size,d//8*size))
        rows.append(dict(direction=d,missing=missing,excess=excess.tolist(),visible=visible.tolist(),
                    mean=float(scores[d].mean()),lowest_phase=int(scores[d].argmin())))
        total+=excess
        missed+=missing
    if output is not None:dest=output
    path=dest/"turn7.webp"
    table.save(path,lossless=True,method=3)
    report=dict(source=record["source"],assembly=record["output"],parts=parts,phase=phase,frames=len(points),
        views=rows,missing=missed,excess=total.tolist(),image=sha(path))
    save(dest/"errors.json",report)
    print(src.name,"lost",missed,"extra",sorted(zip(total.tolist(),parts),reverse=True)[:5],flush=True)


if __name__=="__main__":
    import argparse
    from night_worker import throttle
    from refine_source import ASSETS,PixelCentre,discover,output_folder
    parser=argparse.ArgumentParser()
    parser.add_argument("version")
    parser.add_argument("out")
    parser.add_argument("units",nargs="+")
    args=parser.parse_args()
    throttle(1)
    units=discover(ASSETS)
    for name in args.units:
        survey(PixelCentre(units[name]),output_folder(args.version,name),output_folder(args.out,name),5)