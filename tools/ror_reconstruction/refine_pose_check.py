"""Show inconsistent source silhouettes separately from rendering errors."""
import argparse
import json
import os

import numpy as np
from PIL import Image,ImageDraw

from night_hull import native
from night_review import font,pairs,playback
from night_worker import save,sha,throttle
from refine_consistency import conflicts
from refine_contours import Kernels
from refine_source import ROOT,ASSETS,PixelCentre,discover,output_folder
from refine_suite import verified


def map_conflicts(k,seq,phase,direction,angle):
    orbit=seq.orbit
    cameras=np.stack([np.column_stack([orbit.basis(i,angle),[*orbit.anchor,0]]) for i in range(32)])
    masks=np.stack([np.asarray(seq.frame(i,phase).getchannel("A"))>127 for i in range(32)])
    radius=int(np.ceil(np.linalg.norm(np.maximum(np.abs(orbit.volume_min),np.abs(orbit.volume_max)))))+2
    rays,counts=conflicts(k,cameras,masks,[direction],radius,footprint=True)
    mask=masks[direction]
    chart=np.zeros(mask.shape+(4,),np.uint8)
    chart[mask]=[101,132,157,255]
    blocked=rays[counts>=3]
    chart[blocked[:,1],blocked[:,2]]=[255,150,78,255]
    return Image.fromarray(chart),dict(radius=radius,pixels=len(rays),dilation_px=2,
        histogram=np.bincount(counts,minlength=32).tolist(),conflict_3=len(blocked),conflict_6=int((counts>=6).sum()))


def panel(seq,d,p,old,new,chart,metrics):
    x,y=map(round,seq.orbit.anchor)
    crop=(x-56,y-69,x+56,y+20)
    im=Image.new("RGB",(1440,952),"#0d1620")
    pen=ImageDraw.Draw(im)
    pen.text((30,21),"Положение стоп   /   Соседние виды одной фазы","#eef3f6",font(28,True))
    pen.text((1408,25),f"{seq.unit.name}   /   Фаза {p+1:02} из {seq.period}","#abd3e4",font(21),anchor="ra")
    pen.line((30,67,1410,67),"#344353")
    def tile(i,row,img,title,colour):
        mid=240+i*480
        top=78+row*404
        pic=img.crop(crop).resize((432,343),Image.Resampling.NEAREST)
        im.paste(pic,(mid-216,top),pic)
        pen.text((mid,top+363),title,colour,font(22,True),anchor="mm")
        if i:pen.line((mid-240,top+8,mid-240,top+369),"#273847")
    for i,angle in enumerate(((d-1)%32,d,(d+1)%32)):
        tile(i,0,seq.frame(angle,p),f"Оригинал   /   D{angle:02}","#eef3f6")
    pen.line((30,470,1410,470),"#344353")
    tile(0,1,old,f"До   /   D{d:02}","#ffc487")
    tile(1,1,chart,f"Проверка оригинала   /   D{d:02}","#ff964e")
    tile(2,1,new,f"После   /   D{d:02}","#7ee7c0")
    n=metrics["conflict_3"]
    pen.text((720,885),"Оранжевым выделены точки, которые расходятся минимум с тремя из остальных 31 ракурса.",
             "#eef3f6",font(22),anchor="mm")
    pen.text((720,922),f"Во всём исходном кадре таких пикселей {n} из {metrics['pixels']}. Проверка учитывает округление и допуск в один пиксель.",
             "#b6c8d6",font(20),anchor="mm")
    return im


def review(k,units,case,prior,label):
    version,name=case.split("/")
    dest=output_folder(label,name)
    if dest.exists():raise FileExistsError(dest)
    seq=PixelCentre(units[name])
    folders=[output_folder(v,name) for v in (prior,version)]
    if not all(verified(path) for path in folders):raise ValueError("Invalid source")
    rows=[json.loads((f/"report.json").read_bytes()) for f in folders]
    angle=rows[-1]["angle"]
    if any(r["registration"]!=json.loads(json.dumps(seq.manifest())) or r["angle"]!=angle for r in rows):
        raise ValueError("Registration mismatch")
    d,p=[rows[-1]["after"][key] for key in ("view","phase")]
    image,stats=map_conflicts(k,seq,p,d,angle)
    lib=native(ROOT)
    models=[]
    for f in folders:
        renders=pairs(lib,seq,playback(f/"walk.glb"),angle,d)
        models.append(next(pair[1] for index,pair in enumerate(renders) if index==p))
    dest.mkdir(parents=True)
    file=dest/"source.png"
    panel(seq,d,p,*models,image,stats).save(file)
    save(dest/"source.json",dict(unit=name,direction=d,phase=p,angle=angle,stats=stats,
         cases=[prior+"/"+name,case],sha256=sha(file),glb=[r["hashes"]["walk.glb"] for r in rows],
         reference=rows[-1]["registration"]["sha256"]))
    print(name,d,p+1,stats,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("case")
    parser.add_argument("prior")
    parser.add_argument("label")
    device=os.environ.get("CUDA_VISIBLE_DEVICES")
    throttle(2)
    if device is None:os.environ.pop("CUDA_VISIBLE_DEVICES",None)
    else:os.environ["CUDA_VISIBLE_DEVICES"]=device
    review(Kernels(),discover(ASSETS),**vars(parser.parse_args()))