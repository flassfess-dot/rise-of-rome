"""Show both GLB atlases on identical animated surfaces with matched high-resolution cameras."""
import argparse
import json
import subprocess

import numpy as np
from PIL import Image,ImageDraw

from night_hull import native,render
from night_review import font,playback
from night_worker import save,sha,throttle
from refine_action_bundle import checked
from refine_highlights import encoder_environment
from refine_pilot_review import X,PANEL,GREEN,SOFT,DARK,TXT
from refine_source import ROOT,ASSETS,discover,PixelCentre,output_folder

VIEWS=((27,True),(27,False),(24,False),(20,False),(16,False),(16,True),
       (12,False),(8,False),(8,True),(4,False),(0,False),(0,True),(28,False),(24,True))


def layout(index,d,detail):
    page=Image.new("RGB",(1920,1080),DARK)
    pen=ImageDraw.Draw(page)
    pen.text((23,17),"Жрец    /    Ткань рясы",font=font(37,True),fill=TXT)
    caption="Крупный план" if detail else "Полный рост"
    pen.text((23,77),f"Ракурс D{d:02}     /     {caption}",font=font(24),fill=SOFT)
    pen.text((1897,27),"Одна геометрия, две текстуры",font=font(27,True),fill=GREEN,anchor="ra")
    pen.text((1897,76),f"{index+1:02}   из   {len(VIEWS)}",font=font(24),fill=SOFT,anchor="ra")
    for x,label,col in zip(X,("Игровой спрайт","До правки","После правки"),(TXT,TXT,GREEN)):
        pen.text((x+309,149),label,font=font(30,True),fill=col,anchor="ma")
        pen.rounded_rectangle((x,202,x+617,976),14,PANEL)
    return page


def window(uv,xyz,detail):
    # The crop is constant throughout each clip. Select the outer robe by chart.
    pick=(uv[:,0]*2047>1030)&(uv[:,1]*2047<920) if detail else np.ones(len(uv),bool)
    xy=xyz[:,pick,:2]
    lo=np.floor(xy.min((0,1))).astype(int)
    hi=np.ceil(xy.max((0,1))).astype(int)
    pad=np.array([5,12]) if detail else np.array([4,4])
    left,top=lo-pad
    w,h=hi-lo+2*pad
    return tuple(map(int,(left,top,w,h)))


def page(template,t,crop,ref,lib,points,f,uv,maps,detail):
    x,y,w,h=crop
    k=min(584/w,748/h)
    size=round(w*k),round(h*k)
    # Supersample both 3D images in the same camera. No image-space cleanup.
    scale=int(np.ceil(1.7*k))
    side=max(w,h)*scale
    xy=points.copy()
    xy[:,:2]=(xy[:,:2]-[x,y]+.5)*scale-.5
    layers=[ref.crop((x,y,x+w,y+h))]
    for tex in maps:
        frame=render(lib,xy,f,uv,tex,side)
        layers.append(Image.fromarray(frame[:h*scale,:w*scale]))
    result=template.copy()
    pen=ImageDraw.Draw(result)
    pen.line((20,123,1900,123),fill=PANEL,width=4)
    pen.line((20,123,20+round(1880*(t+1)/40),123),fill=GREEN,width=4)
    pen.text((24,1000),f"Фаза {t+1:02} из 40",font=font(25),fill=SOFT)
    pen.text((1897,1000),"20 фаз/с" if detail else "40 фаз/с",font=font(25),fill=SOFT,anchor="ra")
    for left,tile in zip(X,layers):
        scaled=tile.resize(size,Image.Resampling.LANCZOS)
        result.paste(scaled,(left+309-size[0]//2,589-size[1]//2),scaled)
    return result


def run(folder,dest):
    rec=checked(folder,"result.json")
    parent=output_folder(rec["previous"],"priest")
    checked(parent,"result.json")
    if rec["previous_hash"]!=sha(parent/"result.json"):raise ValueError("Check prior")
    before=playback(parent/"walk.glb")
    after=playback(folder/"walk.glb")
    if any(not np.array_equal(a,b) for a,b in zip(before[:3],after[:3])):
        raise ValueError("Geometry or UV mismatch")
    lib=native(ROOT)
    seq=PixelCentre(discover(ASSETS)["priest"])
    if seq.period!=40 or sha(seq.unit.sheet)!=rec["sheet"]:raise ValueError("Check animation")
    xyz,f,uv,_,_=before
    o=seq.orbit
    maps=[before[3],after[3]]
    dest.mkdir(parents=True,exist_ok=False)
    pending=dest/"compare.build.mp4"
    target=dest/"compare.mp4"
    files={}
    chapters=[]
    count=0
    cmd=["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080",
         "-r","40","-i","-","-an","-filter_threads","1","-c:v","h264_nvenc",
         "-g","40","-forced-idr","1","-force_key_frames","expr:gte(t,n_forced*1.0)",
         "-preset","p4","-tune","hq","-rc","vbr","-cq","11","-b:v","0","-pix_fmt","yuv420p",
         "-movflags","+faststart",str(pending)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,env=encoder_environment()) as stream:
        for i,(d,detail) in enumerate(VIEWS):
            points=xyz/o.meters_per_pixel@o.basis(d,rec["angle"]).T
            points[:,:,:2]+=o.anchor
            box=window(uv,points,detail)
            sheet=layout(i,d,detail)
            p0={27:32,16:7,24:17,8:29}.get(d,12)
            tag=("detail-" if detail else "")+f"D{d:02}.png"
            chapters.append(dict(view=d,start=count/40,poster_phase=p0+1,detail=detail,crop=box,
                                 poster=tag,poster_frame=count+p0*(2 if detail else 1)))
            samples=[]
            for t,pose in enumerate(points):
                picture=page(sheet,t,box,seq.frame(d,t),lib,pose,f,uv,maps,detail)
                if t==p0:
                    picture.save(dest/tag)
                    files[tag]=sha(dest/tag)
                frame=picture.tobytes()
                stream.stdin.write(frame)
                if detail:stream.stdin.write(frame)
                else:samples.append(frame)
            for frame in samples:stream.stdin.write(frame)
            count+=80
            print(d,detail,count,flush=True)
        stream.stdin.close()
        if stream.wait():raise ValueError("Encoding failed")
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=width,height,duration,nb_read_frames,avg_frame_rate","-of","json",str(pending)]))["streams"][0]
    if (int(info["nb_read_frames"])!=count or abs(float(info["duration"])-count/40)>.0001 or info["width"]!=1920
            or info["height"]!=1080 or info["avg_frame_rate"]!="40/1"):raise ValueError(info)
    pending.replace(target)
    files[target.name]=sha(target)
    save(dest/"review.json",dict(files=files,chapters=chapters,stream=info,reference=sha(parent/'walk.glb'),
                                  source=folder.parent.name,model=sha(folder/"result.json"),sheet_ms=seq.unit.ms))
    print(info,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model")
    cli.add_argument("dest")
    args=cli.parse_args()
    throttle(2)
    run(output_folder(args.model,"priest"),output_folder(args.dest,"priest"))