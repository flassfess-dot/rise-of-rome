"""Render the chosen GLBs with matched cameras and a second close view of each cycle."""
import argparse
import json
import subprocess

import numpy as np
from PIL import Image,ImageDraw

from night_hull import native,render
from night_review import font,playback
from night_worker import save,sha,throttle
from refine_action_bundle import checked
from refine_carried import SUPPORTED
from refine_fabric import load,CART,inventory
from refine_fabric_publish import read_maps,actors
from refine_highlights import encoder_environment
from refine_pilot_review import X,PANEL,GREEN,SOFT,DARK,TXT
from refine_source import ROOT,ASSETS,discover,output_folder
from rig_gltf import read_mesh

FULL=60


def layout(name,d,detail,kept,info):
    page=Image.new("RGB",(1920,1080),DARK)
    pen=ImageDraw.Draw(page)
    pen.text((23,17),name,font=font(37,True),fill=TXT)
    caption="Крупный план" if detail else "Общий план"
    pen.text((23,77),f"Ракурс D{d:02}     /     {caption}",font=font(24),fill=SOFT)
    pen.text((1897,27),info,font=font(27,True),fill=GREEN,anchor="ra")
    pen.text((1897,76),"Одинаковая камера для всех трёх изображений",font=font(23),fill=SOFT,anchor="ra")
    labels=("Игровой спрайт","До проверки" if kept else "До правки","Без изменений" if kept else "После правки")
    for x,label,col in zip(X,labels,(TXT,TXT,GREEN)):
        pen.text((x+309,149),label,font=font(30,True),fill=col,anchor="ma")
        pen.rounded_rectangle((x,202,x+617,976),14,PANEL)
    return page


def window(n,views,detail):
    lo=np.floor(np.min([v[:,:,:2].min((0,1)) for v in views],0)).astype(int)
    hi=np.ceil(np.max([v[:,:,:2].max((0,1)) for v in views],0)).astype(int)
    if not detail:return tuple(map(int,(*list(lo-4),*list(hi-lo+9))))
    width,height=hi-lo
    y=.48
    if n in SUPPORTED:y=.58
    if n=="priest":y=.60
    if n in CART:y=.42
    h=int(np.ceil(height*(.72 if n in CART else .64)))
    w=round(h*.79)
    center=lo+(hi-lo)*[.5,y]
    return int(center[0]-w/2),int(center[1]-h/2),w,h


def project(data,seq,angle,d):
    o=seq.orbit
    pts=data[0]/o.meters_per_pixel@o.basis(d,angle).T
    pts[:,:,:2]+=o.anchor
    return pts


def panel(lib,points,data,crop,scale):
    x,y,w,h=crop
    vertices=points.copy()
    vertices[:,:2]=(vertices[:,:2]-[x,y]+.5)*scale-.5
    frame=render(lib,vertices,*data[1:4],max(w,h)*scale)
    return Image.fromarray(frame[:h*scale,:w*scale])


def page(template,t,count,crop,ref,lib,points,data):
    x,y,w,h=crop
    k=min(584/w,748/h)
    size=round(w*k),round(h*k)
    scale=int(np.ceil(k*1.35))
    layers=[ref.crop((x,y,x+w,y+h))]
    for a,b in zip(points,data,strict=True):
        layers.append(panel(lib,a[t],b,crop,scale))
    result=template.copy()
    pen=ImageDraw.Draw(result)
    pen.line((20,123,1900,123),fill=PANEL,width=4)
    pen.line((20,123,20+round(1880*(t+1)/count),123),fill=GREEN,width=4)
    pen.text((24,1000),f"Фаза {t+1:02} из {count}",font=font(25),fill=SOFT)
    pen.text((1897,1000),"Полный цикл за 2 секунды",font=font(25),fill=SOFT,anchor="ra")
    for left,tile in zip(X,layers):
        scaled=tile.resize(size,Image.Resampling.LANCZOS)
        result.paste(scaled,(left+309-size[0]//2,589-size[1]//2),scaled)
    return result


def models(n,rows,db,folder):
    rec=checked(folder,"model.json")
    record=rows[n].copy()
    if n=="priest":
        prior=output_folder("pilots_v1483",n)
        checked(prior,"result.json")
        record.update(version=prior.parent.name,source=sha(prior/"walk.glb"))
    glb,seq,angle,old=load(n,record,db)
    target=folder/glb.name
    if n in SUPPORTED:
        new=playback(target)
    else:
        if n in CART:
            maps=read_maps(target,True)
            rgb=old[3].copy()
            side=len(rgb)//2
            for i,key in enumerate(actors(n)):
                x,y=i%2*side,i//2*side
                rgb[y:y+side,x:x+side]=maps[key]
        else:
            rgb=read_mesh(target)[-1]
        new=(*old[:3],rgb,old[4])
    kept=np.array_equal(old[3],new[3])
    if kept!=(rec["selection"]=="original" and n not in SUPPORTED and n!="priest"):
        raise ValueError("Check texture selection")
    return glb,seq,angle,old,new,kept


def cameras(n):
    if n in SUPPORTED:return [(8,False),(11,True),(16,False),(22,False),(24,True),(0,False)]
    if n=="priest":return [(16,False),(27,True)]
    if n in CART:return [(14,False),(19,True)]
    return [(10,False),(15,True)]


def run(n,rows,db,folder,dest,lib):
    dest.mkdir(exist_ok=True,parents=True)
    glb,seq,angle,old,new,kept=models(n,rows,db,folder)
    pending=dest/"compare.build.mp4"
    target=dest/"compare.mp4"
    files={}
    chapters=[]
    count=0
    cmd=["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080",
         "-r","30","-i","-","-an","-filter_threads","1","-c:v","h264_nvenc",
         "-g","30","-forced-idr","1","-force_key_frames","expr:gte(t,n_forced*1.0)",
         "-preset","p4","-tune","hq","-rc","vbr","-cq","12","-b:v","0","-pix_fmt","yuv420p",
         "-movflags","+faststart",str(pending)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,env=encoder_environment()) as stream:
        for i,(d,detail) in enumerate(cameras(n)):
            points=tuple(project(m,seq,angle,d) for m in (old,new))
            crop=window(n,points,detail)
            info="Исходная текстура сохранена" if kept else "Корзина и текстура" if n in SUPPORTED else "Проверка текстуры"
            template=layout(rows[n]["name"],d,detail,kept,info)
            p0=11 if n in SUPPORTED else 32 if n=="priest" else seq.period//3
            tag=f"D{d:02}.png"
            chapters.append(dict(view=d,start=count/30,poster_phase=p0+1,detail=detail,crop=crop,
                                 poster=tag,poster_frame=count+p0*FULL//seq.period))
            if seq.period>FULL:raise ValueError("Timing would skip keys")
            for t in range(seq.period):
                picture=page(template,t,seq.period,crop,seq.frame(d,t),lib,points,(old,new))
                if t==p0:
                    picture.save(dest/tag,compress_level=2)
                    files[tag]=sha(dest/tag)
                frame=picture.tobytes()
                for repeat in range(t*FULL//seq.period,(t+1)*FULL//seq.period):
                    stream.stdin.write(frame)
                    count+=1
        stream.stdin.close()
        if stream.wait():raise ValueError("Encoding failed")
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-threads","1","-count_frames","-select_streams","v:0",
        "-show_entries","stream=width,height,duration,nb_read_frames,avg_frame_rate","-of","json",str(pending)]))["streams"][0]
    if (int(info["nb_read_frames"])!=count or abs(float(info["duration"])-count/30)>.0001 or info["width"]!=1920
            or info["height"]!=1080 or info["avg_frame_rate"]!="30/1"):raise ValueError(info)
    pending.replace(target)
    files[target.name]=sha(target)
    save(dest/"review.json",dict(files=files,chapters=chapters,stream=info,reference=sha(glb),
                                  source=folder.parent.name,model=sha(folder/"model.json"),sheet_ms=seq.unit.ms))
    print("movie",n,count,flush=True)


def batch(version,label,only=None):
    rows=inventory()
    db=discover(ASSETS)
    lib=native(ROOT)
    for n in only or sorted(rows):
        folder=output_folder(version,n)
        dest=output_folder(label,n)
        if not (folder/"model.json").exists():continue
        if (dest/"review.json").exists():
            if checked(dest,"review.json")["model"]!=sha(folder/"model.json"):raise ValueError("Stale movie")
            continue
        run(n,rows,db,folder,dest,lib)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("version")
    cli.add_argument("dest")
    cli.add_argument("models",nargs="*")
    args=cli.parse_args()
    throttle(2)
    batch(args.version,args.dest,args.models)