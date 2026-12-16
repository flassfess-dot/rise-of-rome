"""Show the exported trireme and the same detail from each of three synchronized sources."""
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
from refine_rigging_sources import NAME
from refine_silhouette_review import frames,percent,read
from refine_source import ROOT,ASSETS,discover,PixelCentre,output_folder

VIEWS=(8,4,1,0,31,30,28,24,20,18,16,12)
DARK="#0f1822"
PANEL="#293b4d"
TXT="#eff5fc"
SOFT="#afc7d9"
GREEN="#77e6ce"
X=(20,651,1282)


def windows(triplets,seq,d,after):
    rect=np.array([im.getbbox() for row in triplets for im in row])
    bounds=(*rect[:,:2].min(0),*rect[:,2:].max(0))
    o=seq.orbit
    pts=after[0]/o.meters_per_pixel
    use=pts[:,:,2].mean(0)>228.
    top=pts[:,use]@o.basis(d,30)[:2].T+o.anchor
    lo,hi=top.min((0,1)),top.max((0,1))
    # Keep a fixed crop over all three tracks and all thirty poses.
    height=max(138.,(hi[0]-lo[0]+30.)*.61,hi[1]-lo[1]+35.)
    if d in (0,16,18,30,31,1):height=max(height,345.-lo[1])
    width=height/.61
    midx=(lo[0]+hi[0])/2.
    top=int(lo[1]-14.)
    return bounds,(round(midx-width/2),top,round(midx+width/2),top+round(height))


def layout(index,d,values):
    page=Image.new("RGB",(1920,1080),DARK)
    pen=ImageDraw.Draw(page)
    pen.text((20,16),"Триера   /   мачта и парус",font=font(34,True),fill=TXT)
    pen.text((20,66),f"Ракурс D{d:02}     ·     {index+1} из {len(VIEWS)}     ·     30 фаз в цикле",
             font=font(22),fill=SOFT)
    a,b=values[:,:,:,0].mean((0,1))
    pen.text((1897,19),f"Совпадение силуэта     {percent(a)}   →   {percent(b)}",
             font=font(27,True),fill=GREEN,anchor="ra")
    pen.text((1897,64),"Среднее по 32 ракурсам и 960 кадрам",font=font(22),fill=SOFT,anchor="ra")
    for x,label,col in zip(X,("Оригинал","До правки","После правки"),(TXT,TXT,GREEN)):
        pen.text((x,117),label,font=font(26,True),fill=col)
        pen.rounded_rectangle((x,159,x+617,643),10,PANEL)
        pen.rounded_rectangle((x,698,x+617,1060),10,PANEL)
    pen.text((20,655),"Крупный план",font=font(24,True),fill=TXT)
    return page


def compose(template,images,box,detail,t):
    page=template.copy()
    pen=ImageDraw.Draw(page)
    pen.line((20,103,1900,103),fill=PANEL,width=3)
    pen.line((20,103,20+round(1880*(t+1)/30),103),fill=GREEN,width=3)
    pen.text((1899,655),f"Фаза {t+1:02} из 30",font=font(22),fill=SOFT,anchor="ra")
    for x,im in zip(X,images,strict=True):
        for crop,w,h,mid in ((box,586,464,401),(detail,595,350,879)):
            tile=im.crop(crop)
            k=min(w/tile.width,h/tile.height)
            tile=tile.resize((round(tile.width*k),round(tile.height*k)),Image.Resampling.LANCZOS)
            page.paste(tile,(x+309-tile.width//2,mid-tile.height//2),tile)
    return page


def run(folder,dest):
    record=checked(folder,"result.json")
    parent=output_folder(record["parent"],NAME)
    original=parent/"walk.glb"
    if record["source"]!=sha(original):raise ValueError("Check original")
    values=np.asarray(read(folder/"scores.json")["values"])
    seq=PixelCentre(discover(ASSETS)[NAME])
    if seq.period!=30 or abs(seq.unit.ms-25.)>.001:raise ValueError("Check clock")
    lib=native(ROOT)
    before,after=playback(original),playback(folder/"walk.glb")
    dest.mkdir(parents=True,exist_ok=False)
    pending=dest/"sail.build.mp4"
    target=dest/"sail.mp4"
    files={}
    chapters=[]
    cmd=["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080",
         "-r","40","-i","-","-an","-filter_threads","1","-c:v","h264_nvenc",
         "-g","90","-forced-idr","1","-force_key_frames","expr:gte(t,n_forced*2.25)",
         "-preset","p4","-tune","hq","-rc","vbr","-cq","13","-b:v","0","-pix_fmt","yuv420p",
         "-movflags","+faststart",str(pending)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,env=encoder_environment()) as stream:
        for i,d in enumerate(VIEWS):
            rows,_=frames(lib,seq,(before,after),d,values)
            box,detail=windows(rows,seq,d,after)
            p0=int(values[d,:,1,0].argmin())
            sheet=layout(i,d,values)
            chapters.append(dict(view=d,start=i*2.25,poster_phase=p0+1,detail=detail))
            samples=[]
            for t,images in enumerate(rows):
                page=compose(sheet,images,box,detail,t)
                if t==p0:
                    f=dest/f"D{d:02}.png"
                    page.save(f)
                    files[f.name]=sha(f)
                samples.append(page.tobytes())
                stream.stdin.write(samples[-1])
            for _ in range(2):
                for frame in samples:stream.stdin.write(frame)
        stream.stdin.close()
        if stream.wait():raise ValueError("Encoding failed")
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=width,height,duration,nb_read_frames,avg_frame_rate","-of","json",str(pending)]))["streams"][0]
    count=seq.period*len(VIEWS)*3
    if (int(info["nb_read_frames"])!=count or abs(float(info["duration"])-count/40)>.0001 or info["width"]!=1920
            or info["height"]!=1080 or info["avg_frame_rate"]!="40/1"):raise ValueError(info)
    pending.replace(target)
    files[target.name]=sha(target)
    save(dest/"review.json",dict(files=files,chapters=chapters,stream=info,reference=sha(original),
                                  source=folder.parent.name,model=sha(folder/"result.json")))
    print(NAME,VIEWS,info["duration"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("dest")
    args=parser.parse_args()
    throttle(2)
    run(output_folder(args.model,NAME),output_folder(args.dest,NAME))