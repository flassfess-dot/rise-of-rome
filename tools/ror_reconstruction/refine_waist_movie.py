"""Camera-locked review of the exported driver, with the whole clip and the lower body in sync."""
import argparse
import json
import subprocess

import numpy as np
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree

from night_hull import native,render
from night_review import font,playback,pairs
from night_worker import save,sha,throttle
from refine_action_bundle import checked
from refine_detach_review import surface
from refine_export import metrics
from refine_silhouette_review import read,encoder_environment
from refine_source import ROOT,ASSETS,output_folder,discover,PixelCentre
from refine_waist_sources import UNITS,cameras

TITLES=("Колесница с лучником","Обычная колесница","Серпоносная колесница")
VIEWS=(24,21,25,23,27,0,16,20,28,8)
COLS=(32,502,972,1442)
BG="#0e1621"
PANEL="#394e60"
INK="#f4f6fb"
DIM="#afbdcd"
NEW="#62e2ce"
GOLD="#ffcf83"


def poster(shots,name,d,t,parts,wide,close):
    page=Image.new("RGB",(1920,1080),BG)
    pen=ImageDraw.Draw(page)
    title="Раздельный импорт" if parts else "Стойка возницы"
    pen.text((32,17),TITLES[UNITS.index(name)]+"   /   "+title,INK,font=font(37,True))
    pen.text((1887,20),f"D{d:02}     /     {t+1:02} из 45",DIM,font=font(29,True),anchor="ra")
    pen.line((32,76,1888,76),"#32465b",width=3)
    pen.line((32,76,32+1856*(t+1)/45,76),NEW,width=3)
    labels=("Исходный спрайт","В сборе","Пустая повозка","Возница") if parts else (
            "Исходный спрайт","До","После","Возница отдельно")
    factor=min(448/(wide[2]-wide[0]),294/(wide[3]-wide[1]))
    for i,(x,im,text) in enumerate(zip(COLS,shots,labels,strict=True)):
        pen.text((x,92),text,NEW if i==2 else GOLD if i==3 else INK,font=font(28,True))
        pen.rectangle((x,140,x+447,437),fill="#213041")
        full=im.crop(wide)
        dims=tuple(max(1,round(a*factor)) for a in full.size)
        full=full.resize(dims,Image.Resampling.LANCZOS)
        start=(x+(448-dims[0])//2,140+(298-dims[1])//2)
        page.paste(full,start,full)
        bounds=tuple(round(start[k%2]+factor*(a-wide[k%2])) for k,a in enumerate(close))
        pen.rectangle(bounds,outline="#e7b46d",width=1)
        pen.rectangle((x,447,x+447,998),fill=PANEL)
        detail=im.crop(close).resize((448,552),Image.Resampling.NEAREST)
        page.paste(detail,(x,447),detail)
    pen.text((32,1020),"Увеличение ×4",GOLD,font=font(25,True))
    pen.text((1887,1021),"Одна фаза и один масштаб во всех колонках. Показ замедлен до 15 фаз в секунду.",
             DIM,font=font(23),anchor="ra")
    return page


def movie(model,target):
    name=model.name
    info=checked(model,"bundle.json")
    parent=output_folder(info["parent"],name)
    if sha(parent/"assembly.glb")!=info["source"]:raise ValueError("Check prior file")
    unit=discover(ASSETS)[name]
    seq=PixelCentre(unit)
    lib=native(ROOT)
    data=np.asarray(read(model/"scores.json")["values"])
    with np.load(model/"standing.npz") as parts, np.load(model/"correction.npz") as controls:
        tree=cKDTree(controls["base"]*float(controls["scale"]))
        positions=controls["points"]
        inside=parts["roles"]=="Driver"
    assembly,driver,cart=[surface(model/(key+".glb"),tree,selected) for key,selected in (
        ("assembly",np.ones_like(inside)),("driver",inside),("cart",~inside))]
    o=seq.orbit
    _,off=cameras(seq)
    def draw(q,object_):
        ids,faces,uv,tex,_=object_
        return render(lib,q[ids],faces,uv,tex,o.canvas_size)
    before=playback(parent/"walk.glb")
    target.mkdir(exist_ok=False,parents=True)
    file=target/"driver.mp4"
    cmd=["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080",
         "-r","15","-i","-","-an","-filter_threads","1","-vf","fps=30","-c:v","h264_nvenc",
         "-g","90","-forced-idr","1","-force_key_frames","expr:gte(t,n_forced*3)","-preset","p4","-tune","hq",
         "-rc","vbr","-cq","13","-b:v","0","-pix_fmt","yuv420p","-movflags","+faststart",str(file)]
    book=[]
    files={}
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,env=encoder_environment()) as stream:
        for d in VIEWS:
            q=positions@o.basis(d,30).T
            q[:,:,:2]+=o.anchor
            lo=np.floor(q[:,:,:2].min((0,1))-9.).astype(int)
            hi=np.ceil(q[:,:,:2].max((0,1))+10.).astype(int)
            wide=tuple(np.r_[lo,hi])
            x,y=np.int32(np.array(o.anchor)+.5)+off[d]+[24,11]
            close=(x,y,x+112,y+138)
            shots=[]
            for t,(ref,prior) in enumerate(pairs(lib,seq,before,30,d)):
                obj=draw(q[t],assembly)
                if abs(metrics(ref,prior)[0]-data[d,t,0,0])>1.e-6:raise ValueError("Wrong baseline")
                if abs(metrics(ref,obj)[0]-data[d,t,1,0])>.0006:raise ValueError("Wrong pose")
                pieces=[ref,prior,obj,draw(q[t],driver)]
                if d in (24,0):pieces.append(draw(q[t],cart))
                shots.append([Image.fromarray(np.asarray(pic)) for pic in pieces])
            for separate in ([False,True] if d in (24,0) else [False]):
                key=("parts" if separate else "compare")+f"_{d:02}.png"
                book.append(dict(view=d,start=len(book)*3,parts=separate,poster=key,phase=9))
                for t,pic in enumerate(shots):
                    show=[pic[i] for i in [0,2,4,3]] if separate else pic[:4]
                    page=poster(show,name,d,t,separate,wide,close)
                    if t==8:
                        path=target/key
                        page.save(path)
                        files[key]=sha(path)
                    stream.stdin.write(page.tobytes())
        stream.stdin.close()
        if stream.wait():raise ValueError("Movie failed")
    meta=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=width,height,duration,nb_read_frames,avg_frame_rate","-of","json",str(file)]))["streams"][0]
    if (int(meta["nb_read_frames"])!=len(book)*90 or meta["width"]!=1920 or meta["height"]!=1080
            or meta["avg_frame_rate"]!="30/1" or float(meta["duration"])!=len(book)*3):
        raise ValueError("Incomplete footage")
    files[file.name]=sha(file)
    save(target/"video.json",dict(files=files,chapters=book,stream=meta,reference=info["source"],model=sha(model/"bundle.json")))
    print(name,meta,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("output")
    parser.add_argument("names",nargs="+",choices=UNITS)
    args=parser.parse_args()
    throttle(2)
    for name in args.names:movie(output_folder(args.model,name),output_folder(args.output,name))