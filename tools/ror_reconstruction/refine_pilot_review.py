"""Compare each approved pilot, source sheet and new animated GLB."""
import argparse
import json
import subprocess

import numpy as np
from PIL import Image,ImageDraw

from night_hull import native
from night_review import font,playback
from night_worker import save,sha,throttle
from refine_action_bundle import checked
from refine_highlights import encoder_environment
from refine_pilot_mesh import PILOTS,pilot_mesh,pilotpath
from refine_export import metrics
from night_review import pairs
from refine_silhouette_review import percent,read
from refine_source import ROOT,ASSETS,discover,PixelCentre,output_folder

TITLES={"villager_default":"Крестьянин","priest":"Жрец","lion":"Лев"}
BASIC=(0,4,8,12,16,20,24,28)
DETAIL={"villager_default":(16,20,24),"lion":(6,16,0),"priest":(27,16,0)}
DARK="#0f1822"
PANEL="#293b4d"
TXT="#eff5fc"
SOFT="#afc7d9"
GREEN="#77e6ce"
X=(20,651,1282)


def crop(rows,n,detail):
    rect=np.array([im.getbbox() for row in rows for im in row])
    l,t=rect[:,:2].min(0)
    r,b=rect[:,2:].max(0)
    if detail:
        if n=="lion":
            t=round(b-(b-t)*.58)
            c=(l+r)/2
            w=min((r-l)/2,(b-t)*.85)
            l,r=round(c-w),round(c+w)
        else:
            c=(l+r)/2
            h=b-t
            t=round(t+h*(.34 if n=="villager_default" else .45))
            if n=="villager_default":b=round(b-h*.19)
            w=min((r-l)/2,(b-t)*.55)
            l,r=round(c-w),round(c+w)
    return (int(l)-3,int(t)-3,int(r)+3,int(b)+3)


def layout(n,index,count,d,values,detail):
    page=Image.new("RGB",(1920,1080),DARK)
    pen=ImageDraw.Draw(page)
    caption="Крупный план   ·   замедлено вдвое" if detail else "Полный цикл"
    pen.text((23,17),TITLES[n],font=font(39,True),fill=TXT)
    pen.text((23,77),f"Ракурс D{d:02}     /     {index+1} из {count}     /     {caption}",
             font=font(24),fill=SOFT)
    a,b=values[:,:,:,0].mean((0,1))
    pen.text((1897,24),f"Силуэт      {percent(a)}   →   {percent(b)}",
             font=font(30,True),fill=GREEN,anchor="ra")
    pen.text((1897,76),f"Среднее по 32 ракурсам и {values.shape[1]*32} кадрам",
             font=font(23),fill=SOFT,anchor="ra")
    for x,label,col in zip(X,("Оригинал","До правки","После правки"),(TXT,TXT,GREEN)):
        pen.text((x+309,154),label,font=font(31,True),fill=col,anchor="ma")
        pen.rounded_rectangle((x,214,x+617,962),14,PANEL)
    return page


def compose(template,images,box,t,values):
    page=template.copy()
    pen=ImageDraw.Draw(page)
    pen.line((20,126,1900,126),fill=PANEL,width=4)
    pen.line((20,126,20+round(1880*(t+1)/len(values)),126),fill=GREEN,width=4)
    pen.text((329,996),f"Фаза {t+1:02} из {len(values)}",font=font(26),fill=SOFT,anchor="ma")
    for j,(x,im) in enumerate(zip(X,images,strict=True)):
        tile=im.crop(box)
        k=min(590/tile.width,710/tile.height)
        tile=tile.resize((round(tile.width*k),round(tile.height*k)),Image.Resampling.LANCZOS)
        page.paste(tile,(x+309-tile.width//2,588-tile.height//2),tile)
        if j:
            pen.text((x+309,996),f"Силуэт в кадре    {percent(values[t,j-1,0])}",
                     font=font(26),fill=GREEN if j==2 else SOFT,anchor="ma")
    return page


def run(n,folder,dest):
    record=checked(folder,"result.json")
    original=pilotpath(n)
    values=np.asarray(read(folder/"scores.json")["values"])
    seq=PixelCentre(discover(ASSETS)[n])
    angle=PILOTS[n][2]
    if record["source"]!=sha(original) or record["sheet"]!=sha(seq.unit.sheet):
        raise ValueError("Check original")
    lib=native(ROOT)
    before,after=pilot_mesh(n),playback(folder/"walk.glb")
    worst=int(np.unravel_index(values[:,:,1,0].argmin(),values.shape[:2])[0])
    views=[(d,False) for d in dict.fromkeys((*BASIC,worst))]+[(d,True) for d in DETAIL[n]]
    dest.mkdir(parents=True,exist_ok=False)
    pending=dest/"compare.build.mp4"
    target=dest/"compare.mp4"
    files={}
    chapters=[]
    count=0
    cmd=["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080",
         "-r","40","-i","-","-an","-filter_threads","1","-c:v","h264_nvenc",
         "-g","40","-forced-idr","1","-force_key_frames","expr:gte(t,n_forced*1.0)",
         "-preset","p4","-tune","hq","-rc","vbr","-cq","13","-b:v","0","-pix_fmt","yuv420p",
         "-movflags","+faststart",str(pending)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,env=encoder_environment()) as stream:
        for i,(d,detail) in enumerate(views):
            rows=[]
            for j,((src,a),(_,b)) in enumerate(zip(pairs(lib,seq,before,angle,d),pairs(lib,seq,after,angle,d),strict=True)):
                if not np.allclose([metrics(src,im) for im in (a,b)],values[d,j],rtol=0.,atol=.000001):
                    raise ValueError(f"Different scores {n} {d} {j}")
                rows.append((src,a,b))
            if len(rows)!=seq.period:raise ValueError("Check period")
            box=crop(rows,n,detail)
            p0=22 if detail and n=="villager_default" else int(values[d,:,1,0].argmin())
            sheet=layout(n,i,len(views),d,values,detail)
            slow=2 if detail else 1
            loops=1 if detail else (3 if n=="lion" else 2)
            tag=("detail-" if detail else "")+f"D{d:02}.png"
            chapters.append(dict(view=d,start=count/40,poster_phase=p0+1,detail=detail,crop=box,
                                 poster=tag,poster_frame=count+p0*slow))
            samples=[]
            for t,images in enumerate(rows):
                page=compose(sheet,images,box,t,values[d])
                if t==p0:
                    page.save(dest/tag)
                    files[tag]=sha(dest/tag)
                samples.append(page.tobytes())
                for _ in range(slow):stream.stdin.write(samples[-1])
            for _ in range(loops-1):
                for frame in samples:stream.stdin.write(frame)
            count+=len(samples)*slow*loops
        stream.stdin.close()
        if stream.wait():raise ValueError("Encoding failed")
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=width,height,duration,nb_read_frames,avg_frame_rate","-of","json",str(pending)]))["streams"][0]
    if (int(info["nb_read_frames"])!=count or abs(float(info["duration"])-count/40)>.0001 or info["width"]!=1920
            or info["height"]!=1080 or info["avg_frame_rate"]!="40/1"):raise ValueError(info)
    pending.replace(target)
    files[target.name]=sha(target)
    save(dest/"review.json",dict(files=files,chapters=chapters,stream=info,reference=sha(original),
                                  source=folder.parent.name,model=sha(folder/"result.json"),sheet_ms=seq.unit.ms))
    print(n,info["duration"],count,worst,seq.unit.ms,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("dest")
    parser.add_argument("names",nargs="+",choices=PILOTS)
    args=parser.parse_args()
    throttle(2)
    for name in args.names:
        run(name,output_folder(args.model,name),output_folder(args.dest,name))