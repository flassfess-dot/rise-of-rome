"""Independent reimport, frame scores and before/after review for refined skinned models."""
import argparse
import json
import os
import subprocess
import time

import numpy as np
from PIL import Image,ImageDraw

from audit_export import validate
from night_worker import BLENDER, HERE, VALIDATOR, save, sha, throttle
from night_review import playback, pairs, similarity, font, tile, movie
from refine_fit import Skin, fit
from refine_shape import prepare,cached_surface,ROOT
from texture import bake,verify_glb


def metrics(src,model):
    iou,err=similarity(src,model)
    a=np.asarray(src)[:,:,3]>127
    b=np.asarray(model)[:,:,3]>127
    lo,hi=np.where(a)[0][[0,-1]]
    cut=round(lo+(hi-lo)*2/3)
    bottom=(a[cut:]&b[cut:]).sum()/max(1,(a[cut:]|b[cut:]).sum())
    return float(iou),float(bottom),float(err)


def measure(lib,seq,angle,before,after,tick):
    stats=np.empty((32,seq.period,2,3))
    for d in range(32):
        if not d%8:
            tick(f"Checking direction {d}")
        for p,(x,y) in enumerate(zip(pairs(lib,seq,before,angle,d),pairs(lib,seq,after,angle,d))):
            stats[d,p]=metrics(x[0],x[1]),metrics(x[0],y[1])
    return stats


def summary(data,ratios):
    worst=np.unravel_index(data[:,:,0].argmin(),data.shape[:2])
    return dict(mean=float(data[:,:,0].mean()),worst=float(data[:,:,0].min()),
                view=int(worst[0]),phase=int(worst[1]),bottom=float(data[[0,16],:,1].mean()),
                rgb_mae=float(data[:,:,2].mean()),stretch=float(np.percentile(ratios,99)),
                compression=float(np.percentile(ratios,1)),keys_99=int((data[:,:,0]>=.99).sum()))


def still(name,d,p,n,src,a,b,scores):
    sheet=Image.new("RGB",(1440,600),"#0d1620")
    pen=ImageDraw.Draw(sheet)
    pen.text((30,21),name,"#f0f3f5",font(28,True))
    pen.text((1408,25),f"D{d:02}    /    Фаза {p+1:02} из {n}","#9bc9d9",font(21),anchor="ra")
    pen.line((30,67,1410,67),"#344353")
    labels=["Оригинал",f"До    {scores[0,0]:.1%}",f"После    {scores[1,0]:.1%}"]
    for i,(im,label) in enumerate(zip([src,a,b],labels)):
        x=240+i*480
        tile(sheet,im,x,304,450)
        pen.text((x,555),label,["#eef2f4","#ffbf78","#7ee7c0"][i],font(24,True),anchor="mm")
        if i:pen.line((x-240,89,x-240,571),"#283948")
    return sheet


def film(lib,seq,angle,before,after,stats,dest,tick,views):
    tmp=dest/"progress.mp4"
    cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1440x600",
         "-r","30","-i","-","-an","-filter_threads","1","-c:v","h264_nvenc",
         "-preset","p4","-tune","hq","-rc","vbr","-cq","16","-b:v","0","-pix_fmt","yuv420p",
         "-movflags","+faststart",str(tmp)]
    n=seq.period
    starts={}
    frames=0
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,
                          env={k:v for k,v in os.environ.items() if k!="CUDA_VISIBLE_DEVICES"}) as stream:
        for d in dict.fromkeys(views):
            tick(f"Video D{d:02}")
            starts[d]=frames
            for p,((src,a),(_,b)) in enumerate(zip(pairs(lib,seq,before,angle,d),pairs(lib,seq,after,angle,d))):
                im=still(seq.unit.name,d,p,n,src,a,b,stats[d,p])
                if (d,p)==np.unravel_index(stats[:,:,1,0].argmin(),(32,n)):
                    im.save(dest/"worst.png")
                if (d,p)==np.unravel_index(stats[:,:,0,0].argmin(),(32,n)):
                    im.save(dest/"old-worst.png")
                raw=im.tobytes()
                for _ in range(2 if d in (0,10,16) else 1):
                    stream.stdin.write(raw)
                    frames+=1
        stream.stdin.close()
        if stream.wait():
            raise RuntimeError("Movie encoding failed")
    count=subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-count_frames",
                                   "-show_entries","stream=nb_read_frames","-of","csv=p=0",str(tmp)],text=True)
    if int(count)!=frames:raise ValueError("Movie did not decode in full")
    tmp.replace(dest/"compare.mp4")
    return dict(frames=frames,starts=starts)


def export(unit,seq,lib,ang,pose,mesh,skin,prev,dest,tick,samples=4,paint=True,all_phases=False):
    dest.mkdir(parents=True,exist_ok=True)
    refs=dest/"views"
    refs.mkdir(exist_ok=True)
    for d in range(32):
        seq.frame(d,pose).save(refs/f"{d:02}.png")
    if paint:
        import torch
        torch.cuda.empty_cache()
    tick("Baking and reimporting")
    bake(seq.orbit,ang,refs,mesh.vertices,mesh.faces,1024,dest)
    verify_glb((dest/"model.glb").read_bytes(),len(mesh.faces),1024)
    skin.export(mesh.vertices,dest,unit,seq.orbit.meters_per_pixel)
    if paint:
        from refine_color import tune_atlas
        tick("Refining the shared texture")
        tune_atlas(seq,ang,dest/"walk.glb",dest/"paint.glb",rows=min(seq.period,24),full=all_phases)
        torch.cuda.empty_cache()
        (dest/"walk.glb").replace(dest/"unpainted.glb")
        (dest/"paint.glb").replace(dest/"walk.glb")
    return assess(unit,seq,lib,ang,pose,skin,prev,dest,tick,samples,paint)


def assess(unit,seq,lib,ang,pose,skin,prev,dest,tick,samples,paint):
    checks=validate(dest/"walk.glb",VALIDATOR,dest/"validation.json")
    if checks["numErrors"]:
        raise ValueError("glTF validation failed")
    tick("Checking subframes in Blender")
    subprocess.run([str(BLENDER),"--background","--factory-startup","--threads","2","--python-exit-code","1",
                    "--python",str(HERE/"night_check.py"),"--",str(dest),str(seq.period),str(unit.ms),str(samples)],
                   check=True)
    geo=json.loads((dest/"geometry.json").read_bytes())
    hits=geo["crossing_pairs"]
    if len(hits)!=seq.period*samples or geo["bones"]!=len(skin.names):
        raise ValueError("Missing animation samples")
    before,after=playback(prev/"walk.glb"),playback(dest/"walk.glb")
    if len(before[0])!=len(after[0]) or len(after[0])!=seq.period:
        raise ValueError("Cycle mismatch")
    stats=measure(lib,seq,ang,before,after,tick)
    save(dest/"scores.json",dict(axes=["direction","phase","before/after","IoU/bottom/RGB"],values=stats.tolist()))
    old,new=[summary(stats[:,:,i],data[-1]) for i,data in enumerate((before,after))]
    peak=int(np.argmax(hits))/samples
    d=new["view"]
    near=round(peak)%seq.period
    for p,((src,a),(_,b)) in enumerate(zip(pairs(lib,seq,before,ang,d),pairs(lib,seq,after,ang,d))):
        if p==near:
            still(unit.name,d,p,seq.period,src,a,b,stats[d,p]).save(dest/"peak-nearest.png")
            break
    views=[12,8,0,20,24,16,10,old["view"],(d-1)%32,d,(d+1)%32]
    video=film(lib,seq,ang,before,after,stats,dest,tick,views)
    report=dict(name=unit.name,registration=seq.manifest(),baseline=str(prev),bind=pose,
                angle=ang,shared_texture_fit=paint,before=old,after=new,checks=[checks["numErrors"],checks["numWarnings"]],
                topology=geo["topology"],loop_error=geo["loop_error_m"],max_pairs=max(hits),
                hit_samples=int(np.count_nonzero(hits)),samples=len(hits),peak=peak,video=video,
                previous_hash=sha(prev/"walk.glb"),
                hashes={p:sha(dest/p) for p in ["walk.glb","compare.mp4","scores.json","geometry.json"]})
    if "corrective" in geo:
        for path in ("correction.npz","corrective.json"):
            report["hashes"][path]=sha(dest/path)
    save(dest/"report.json",report)
    tick({k:report[k] for k in ("before","after","max_pairs","loop_error")})
    return report


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("names",nargs="+")
    parser.add_argument("--version",required=True)
    parser.add_argument("--reuse",action="store_true")
    parser.add_argument("--samples",type=int,default=4)
    args=parser.parse_args()
    throttle(2)
    for name in args.names:
        t=time.monotonic()
        def tick(msg):
            print(name,round(time.monotonic()-t,1),msg,flush=True)
        from refine_source import output_folder
        dest=output_folder(args.version,name)
        if (dest/"report.json").exists():
            raise FileExistsError(dest)
        unit,seq,lib,clouds,bind,ang,step,prev=prepare(name,tick)
        m=cached_surface(lib,seq,bind,ang,step*.60)
        skin=Skin.load(ROOT/"rigs"/(name+".npz")) if args.reuse else fit(unit,m,clouds,bind,tick)
        dest.mkdir(exist_ok=True,parents=True)
        skin.save(dest/"skin.npz")
        export(unit,seq,lib,ang,bind,m,skin,prev,dest,tick,args.samples,paint=False)
        del seq,clouds


if __name__=="__main__":
    main()
