"""Show the reference, the stored wheel colours and the imported PBR response under two suns."""
import argparse
import json
import subprocess

import numpy as np
from PIL import Image,ImageDraw

from night_hull import native,render
from night_review import font,playback
from night_worker import BLENDER,HERE,throttle,save,sha
from refine_source import discover,ASSETS,PixelCentre,output_folder,ROOT
from refine_rim_review import focus
from refine_suite import verified


def review(src,dest):
    stage=None
    if (src/"actors.json").exists():
        from refine_actor_stage import Stage
        info=json.loads((src/"actors.json").read_bytes())
        stage=Stage(output_folder(info["rig"],src.name),src)
        path=src/"assembly.glb"
    else:
        record=json.loads((src/"corrective.json").read_bytes())["standing"]
        path=src/"walk.glb"
        if not verified(src) or "finish" not in record or record["output"]!=sha(path):
            raise ValueError("Check the registered export")
    dest.mkdir(parents=True,exist_ok=True)
    target=dest/"wheels.png"
    if target.exists():raise FileExistsError(target)
    lib=native(ROOT)
    seq=PixelCentre(discover(ASSETS)[src.name])
    o=seq.orbit
    if stage is None:xyz,faces,uv,tex,_=playback(path)
    shots=[]
    rows=[]
    for d,p in [(0,8),(16,8),(3,22)] if stage else [(0,5),(16,5),(3,22)]:
        a=o.basis(d,30)
        axes=a.T@np.diag([1,-1,1])
        crop=focus(src.name,o,d)
        u,v=np.mean(np.array(crop).reshape(2,2),axis=0)-np.array(o.anchor)-.5
        position=a.T@np.array([u,v,700])*o.meters_per_pixel
        if stage:raw=Image.fromarray(stage.draw(stage.projected(d)[p]))
        else:
            pts=xyz[p]/o.meters_per_pixel@a.T
            pts[:,:2]+=o.anchor
            raw=Image.fromarray(render(lib,pts,faces,uv,tex,o.canvas_size))
        rows.append([seq.frame(d,p).crop(crop),raw.crop(crop)])
        shots.append(dict(axes=axes.tolist(),position=position.tolist(),d=d,p=p))
    save(dest/"lighting.json",dict(source=str(path),glb=sha(path),shots=shots,
        ms=seq.unit.ms,span=(crop[2]-crop[0])*o.meters_per_pixel))
    result=subprocess.run([str(BLENDER),"--background","--factory-startup","--threads","2","--python-exit-code","1",
        "--python",str(HERE/"refine_material_blender.py"),"--",str(dest),"--lighting"],
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding="utf-8",errors="replace")
    if result.returncode or "MATERIAL_CHECK 6" not in result.stdout:raise RuntimeError(result.stdout[-1650:])
    canvas=Image.new("RGB",(1536,1302),"#0d1926")
    pen=ImageDraw.Draw(canvas)
    title={"chariot_archer":"Колесница с лучником","chariot":"Колесница","scythed_chariot":"Парная упряжка"}[src.name]
    pen.text((20,16),title+"    /    Материал колёс",font=font(27,True),fill="#f3f5fb")
    pen.text((20,56),"В правой паре меняется только направление основного света в Blender. Свойства металла подобраны по виду спрайта.",
             font=font(19),fill="#b1c9df")
    for j,title in enumerate(["Оригинал","Цвета модели","Свет слева","Свет справа"]):
        pen.text((192+384*j,111),title,font=font(23,True),fill="#7ae3c8" if j>=2 else "#f3f5fb",anchor="mm")
    areas=[]
    for i,(row,pics) in enumerate(zip(shots,rows,strict=True)):
        d,p=row["d"],row["p"]
        for j in range(2):
            with Image.open(dest/f"light{j}_{d}_{p}.png") as file:pics.append(file.convert("RGBA"))
        for j,im in enumerate(pics):
            sample=im.resize((368,368),Image.Resampling.NEAREST) if j<2 else im
            canvas.paste(sample,(8+384*j,135+i*384),sample)
        a,b=(np.asarray(im).astype(float) for im in pics[-2:])
        if not np.array_equal(a[:,:,3],b[:,:,3]):raise ValueError("Pose or framing changed")
        hits=int(((np.abs(a[:,:,:3]-b[:,:,:3]).max(2)>10)&(a[:,:,3]>127)).sum())
        if hits<100:raise ValueError("No lighting response")
        areas.append(hits)
        pen.text((12,137+i*384),f"D{d:02} · {p+1:02}",font=font(16,True),fill="#eac98d")
    canvas.save(target)
    save(dest/"wheels.json",dict(source=sha(path),image=sha(target),changed_pixels=areas,
         shots=[[t["d"],t["p"]] for t in shots],frames=6))
    print("Studio",target,areas,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("version")
    parser.add_argument("output")
    parser.add_argument("--unit",default="chariot_archer")
    args=parser.parse_args()
    throttle(2)
    review(*[output_folder(ver,args.unit) for ver in (args.version,args.output)])