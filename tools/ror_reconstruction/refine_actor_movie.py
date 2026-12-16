"""Review independent GLBs, their composition and the same camera in the original frames."""
import argparse
import json
import subprocess
import numpy as np
from PIL import Image,ImageDraw

from night_review import font,playback,pairs
from night_worker import sha,save,throttle
from refine_actor_stage import Stage
from refine_action_bundle import checked
from refine_export import metrics
from refine_silhouette_fit import read
from refine_silhouette_review import encoder_environment
from refine_source import output_folder
from refine_waist_movie import BG,PANEL,INK,DIM,NEW,GOLD,COLS
from refine_waist_sources import cameras


ORDER=[(24,"rear"),(0,"parts"),(24,"compare"),(25,"rear"),(23,"rear"),(21,"compare"),
       (27,"compare"),(0,"compare"),(16,"compare"),(16,"parts"),(8,"rear"),(8,"parts"),
       (20,"compare"),(28,"compare"),(24,"parts")]


GAIT=[(24,"horse"),(20,"horse"),(16,"horse"),(0,"horse"),(28,"horse"),(24,"rear"),
      (24,"stride"),(25,"stride"),(23,"stride"),(20,"stride"),(16,"stride"),(0,"stride"),
      (28,"stride"),(8,"stride"),(0,"parts")]


def poster(shots,d,t,kind,wide,close,heading=None):
    page=Image.new("RGB",(1920,1080),BG)
    pen=ImageDraw.Draw(page)
    title,labels={
        "donor":("Круп и задние ноги   /   Перенос с коня всадника",["Тяжёлая кавалерия в игре","Конь до переноса","Конь после переноса","В сборе"]),
        "flank":(heading,["Парная упряжка в игре","Конь до правки","Конь после правки","В сборе"]),
        "coat":(heading,["Оригинал в игре","Конь до правки","Конь после правки","В сборе"]),
        "team":(heading,["Оригинал в игре","До правки","После правки","Без колесницы"]),
        "person":(heading,["Оригинал в игре","До правки","После правки","Фигура отдельно"]),
        "wheel":(heading,["Оригинал в игре","До правки","После правки","Колесница отдельно"]),
        "horse":("Круп и задние ноги",["Конь до правки","Конь после правки","Оригинал в игре","В сборе"]),
        "stride":("Конь в упряжке",["Оригинал","До правки","После правки","Конь отдельно"]),
        "parts":("Три отдельные модели",["Конь с упряжью","Колесница с оглоблями","Лучник","В сборе"]),
        "rear":("Вид через раму",["Оригинал","Колесница","Добавили коня","Добавили лучника"]),
        "compare":("Сравнение с игрой",["Оригинал","До разделения","Собрано из трёх GLB","Без лучника"])}[kind]
    pen.text((32,17),title,INK,font=font(37,True))
    pen.text((1887,20),f"D{d:02}     /     {t+1:02} из 45",DIM,font=font(29,True),anchor="ra")
    pen.line((32,76,1888,76),"#32465b",width=3)
    pen.line((32,76,32+1856*(t+1)/45,76),NEW,width=3)
    for i,(x,im,text) in enumerate(zip(COLS,shots,labels,strict=True)):
        pen.text((x,96),text,NEW if i==({"horse":1,"compare":2,"stride":2,"wheel":2,"person":2,"team":2,"donor":2,"flank":2,"coat":2}.get(kind,3)) else INK,font=font(26,True))
        pen.rectangle((x,142,x+447,437),fill="#213041")
        full=im.crop(wide)
        s=min(446/full.width,294/full.height)
        full=full.resize((round(s*full.width),round(s*full.height)),Image.Resampling.LANCZOS)
        start=(x+(448-full.width)//2,142+(296-full.height)//2)
        page.paste(full,start,full)
        pen.rectangle((x,447,x+447,998),fill=PANEL)
        if kind=="parts":
            sub=im.crop(close[i])
            ratio=min(425/sub.width,532/sub.height)
            detail=sub.resize((round(sub.width*ratio),round(sub.height*ratio)),Image.Resampling.NEAREST)
            page.paste(detail,(x+(448-detail.width)//2,447+(552-detail.height)//2),detail)
        else:
            bounds=tuple(round(start[k%2]+s*(a-wide[k%2])) for k,a in enumerate(close))
            pen.rectangle(bounds,outline=GOLD,width=1)
            detail=im.crop(close).resize((448,552),Image.Resampling.NEAREST)
            page.paste(detail,(x,447),detail)
    hint="Внизу каждая модель увеличена отдельно" if kind=="parts" else "Внизу один участок во всех колонках"
    if kind=="flank":hint="Слева конь из парной упряжки с открытым боком"
    pen.text((32,1020),hint,GOLD,font=font(23,True))
    label="Всадник  •  30 фаз за цикл      Колесница  •  45 фаз" if kind=="donor" else "Одна фаза шага во всех колонках   •   15 фаз в секунду"
    pen.text((1887,1021),label,DIM,font=font(23),anchor="ra")
    return page


def encoder(file):
    return ["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080",
         "-r","15","-i","-","-an","-filter_threads","1","-vf","fps=30","-c:v","h264_nvenc",
         "-g","90","-forced-idr","1","-force_key_frames","expr:gte(t,n_forced*3)","-preset","p4","-tune","hq",
         "-rc","vbr","-cq","13","-b:v","0","-pix_fmt","yuv420p","-movflags","+faststart",str(file)]


def probe(file,count):
    meta=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=width,height,duration,nb_read_frames,avg_frame_rate","-of","json",str(file)]))["streams"][0]
    if (int(meta["nb_read_frames"])!=count*90 or meta["width"]!=1920 or meta["height"]!=1080
            or meta["avg_frame_rate"]!="30/1" or float(meta["duration"])!=count*3):
        raise ValueError("Incomplete footage")
    return meta


def movie(src,model,dest):
    rec=checked(model,"actors.json")
    scene=Stage(src,model)
    prior=output_folder(rec["parent"],src.name)
    gait="previous" in rec
    if gait:
        previous=output_folder(rec["previous"],src.name)
        before=Stage(prior,previous)
    else:before=playback(prior/"walk.glb")
    seq=scene.seq
    o=seq.orbit
    _,off=cameras(seq)
    if not gait:data=np.asarray(read(src/"scores.json")["values"])
    dest.mkdir(exist_ok=False,parents=True)
    file=dest/"models.mp4"

    cmd=encoder(file)
    book=[]
    files={}
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,env=encoder_environment()) as stream:
        for d,kind in (GAIT if gait else ORDER):
            q=scene.projected(d)
            lo=np.floor(q[:,:,:2].min((0,1))-10.).astype(int)
            hi=np.ceil(q[:,:,:2].max((0,1))+11.).astype(int)
            wide=tuple(np.r_[lo,hi])
            x,y=np.int32(np.array(o.anchor)+.5)+off[d]+[24,11]
            close=(x,y,x+112,y+138)
            if kind in ("horse","stride"):
                c=np.asarray(o.anchor)+(o.basis(d,30)@np.array([0.,-37.,69.]))[:2]
                x,y=np.rint(c-[78.,96.]).astype(int)
                close=(x,y,x+156,y+192)
            if kind=="parts":
                close=[]
                for name in ("horse","chariot","archer",None):
                    a=q[:,scene.actors[name][0],:2] if name else q[:,:,:2]
                    close.append(tuple(np.r_[np.floor(a.min((0,1))-3),np.ceil(a.max((0,1))+4)].astype(int)))
            key=kind+f"_{d:02}.png"
            book.append(dict(view=d,start=len(book)*3,kind=kind,poster=key,phase=9))
            if gait:
                original=before.projected(d)
                frames=((seq.frame(d,t),before.draw(original[t])) for t in range(45))
            else:frames=pairs(scene.lib,seq,before,30,d)
            for t,(ref,old) in enumerate(frames):
                obj=scene.draw(q[t])
                if not gait and abs(metrics(ref,old)[0]-data[d,t,0,0])>1.e-6:raise ValueError("Wrong baseline")
                if not gait and abs(metrics(ref,obj)[0]-data[d,t,1,0])>.0006:raise ValueError("Wrong pose")
                if kind=="horse":shots=[before.draw(original[t],1),scene.draw(q[t],1),ref,obj]
                elif kind=="stride":shots=[ref,old,obj,scene.draw(q[t],1)]
                elif kind=="parts":shots=[scene.draw(q[t],k) for k in (1,2,4)]+[obj]
                elif kind=="rear":shots=[ref,scene.draw(q[t],2),scene.draw(q[t],3),obj]
                else:shots=[ref,old,obj,scene.draw(q[t],3)]
                page=poster([Image.fromarray(np.asarray(pic)) for pic in shots],d,t,kind,wide,close)
                if t==8:
                    path=dest/key
                    page.save(path)
                    files[key]=sha(path)
                stream.stdin.write(page.tobytes())
            print(d,kind,flush=True)
        stream.stdin.close()
        if stream.wait():raise ValueError("Movie failed")
    meta=probe(file,len(book))
    files[file.name]=sha(file)
    save(dest/"video.json",dict(files=files,chapters=book,stream=meta,reference=sha(previous/"actors.json") if gait else sha(prior/"walk.glb"),
                                model=sha(model/"actors.json")))
    print(meta,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("src","model","dest"):parser.add_argument(arg)
    args=parser.parse_args()
    throttle(2)
    movie(*(output_folder(path,"chariot_archer") for path in (args.src,args.model,args.dest)))