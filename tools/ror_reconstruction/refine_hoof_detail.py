"""Replay all 1,440 frames after export. Fixed enlarged panels follow the same region for a full stride."""
import argparse
import json
import subprocess
import numpy as np
from PIL import Image,ImageDraw

from night_hull import native
from night_review import font,playback
from night_worker import save,sha,throttle
from refine_phase_motion import transition,summary,smoothness
from refine_asset_diagnose import entries,load_export
from refine_silhouette_review import read,frames,encoder_environment,percent
from refine_source import ROOT,ASSETS,output_folder,discover
from refine_tail_detail import BACKGROUND,LINE,TEXT,DIM,HIGHLIGHT,AMBER,PANELS


def region(seq,leg,d):
    projection=leg@seq.orbit.basis(d,30)[:2].T+seq.orbit.anchor
    low=projection.min(0)
    high=projection.max(0)
    a,b=np.floor(.5*(low+high)+.5).astype(int)
    window=(int(a)-76,int(b)-58,int(a)+76,int(b)+58)
    if np.min(low-window[:2])<4. or np.min(window[2:]-high)<4.:
        raise ValueError("Selected crop does not include the full path")
    return window


def layout(d,j,window,tags):
    page=Image.new("RGB",(1920,1080),BACKGROUND)
    pen=ImageDraw.Draw(page)
    pen.text((32,17),"Колесница с лучником   /   задняя нога лошади",TEXT,font=font(36,True))
    pen.text((1886,22),f"Ракурс D{d:02}     /     {j+1:02} из 32",DIM,font=font(28,True),anchor="ra")
    pen.line((32,76,1887,76),LINE,width=3)
    y,x=np.where(tags.max(0)>0)
    box=(int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1))
    w,h=box[2]-box[0],box[3]-box[1]
    scale=min(1.,588/w,367/h)
    size=round(scale*w),round(scale*h)
    left,top=(608-size[0])//2,144+(376-size[1])//2
    for px,title in zip(PANELS,("Исходный спрайт","До","После"),strict=True):
        pen.text((px,91),title,HIGHLIGHT if title=="После" else TEXT,font=font(30,True))
        pen.rectangle((px,142,px+607,519),fill="#223040")
        pen.rectangle((px,530,px+607,993),fill="#44566b")
    pen.text((32,1010),"Фрагмент ×4",AMBER,font=font(27,True))
    pen.text((960,1010),"Один цикл  •  45 фаз  •  15 фаз в секунду",DIM,font=font(25),anchor="ma")
    return page,(box,size,left,top,scale,window)


def draw(sheet,setup,pic,score,t):
    page=sheet.copy()
    pen=ImageDraw.Draw(page)
    box,size,left,top,scale,window=setup
    pen.line((32,76,32+1855*(t+1)/45,76),HIGHLIGHT,width=3)
    pen.text((1887,1010),f"Фаза {t+1:02} из 45",TEXT,font=font(27,True),anchor="ra")
    for j,(px,im) in enumerate(zip(PANELS,pic,strict=True)):
        if j:pen.text((px+608,96),"IoU   "+percent(score[j-1,0]),DIM,font=font(25),anchor="ra")
        small=im.crop(box)
        if small.size!=size:small=small.resize(size,Image.Resampling.LANCZOS)
        page.paste(small,(px+left,top),small)
        x,y,u,v=window
        coords=(px+left+round((x-box[0])*scale),top+round((y-box[1])*scale),
                px+left+round((u-box[0])*scale)-1,top+round((v-box[1])*scale)-1)
        pen.rectangle((max(px,coords[0]),max(142,coords[1]),min(px+607,coords[2]),min(519,coords[3])),
                      outline=AMBER,width=1)
        detail=im.crop(window).resize((608,464),Image.Resampling.NEAREST)
        page.paste(detail,(px,530),detail)
    return page


def movie(batch,model,patch,target):
    name="chariot_archer"
    unit=discover(ASSETS)[name]
    row=next(r for r in entries(batch)[1] if r[0]==name)
    seq,before,scores,orig=load_export(row,unit)
    info=read(model/"result.json")
    data=np.asarray(read(model/"scores.json")["values"])
    if (info["source"]!=row[-1] or info["patch"]!=sha(patch/"fit.json")
            or any(sha(patch/f)!=h for f,h in read(patch/"fit.json")["files"].items())
            or any(sha(model/f)!=h for f,h in info["files"].items())
            or not np.array_equal(data[:,:,0],scores)):raise ValueError("Unexpected source")
    after=playback(model/"walk.glb")
    leg=np.load(patch/"patch.npz")["distance"]<19.
    src=output_folder(row[1],name)
    points=np.concatenate([np.load(x/"correction.npz")["points"][:,leg].reshape(-1,3) for x in (src,model)])
    lib=native(ROOT)
    target.mkdir(exist_ok=False,parents=True)
    file=target/"detail.mp4"
    cmd=["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080",
         "-r","15","-i","-","-an","-filter_threads","1","-vf","fps=30","-c:v","h264_nvenc",
         "-g","90","-forced-idr","1","-force_key_frames","expr:gte(t,n_forced*3)","-preset","p4","-tune","hq",
         "-rc","vbr","-cq","13","-b:v","0","-pix_fmt","yuv420p","-movflags","+faststart",str(file)]
    deltas=np.empty((32,seq.period,6),np.int64)
    book=[]
    files={}
    worst=int(np.unravel_index(data[:,:,1,0].argmin(),data.shape[:2])[0])
    order=list(dict.fromkeys([9,16,0,2,25,worst,8,10,15,17,31,1,24,26,*range(32)]))
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,env=encoder_environment()) as stream:
        for i,d in enumerate(order):
            images,tags=frames(lib,seq,(before,after),d,data)
            window=region(seq,points,d)
            sheet,setup=layout(d,i,window,tags)
            t0={9:29,16:29,0:24,2:34,25:17}.get(d,int(data[d,:,1,0].argmin()))
            book.append(dict(view=d,start=i*3,window=window,poster_phase=t0+1))
            for t,pic in enumerate(images):
                deltas[d,t]=transition(pic,images[(t+1)%seq.period])
                page=draw(sheet,setup,pic,data[d,t],t)
                if t==t0:
                    path=target/f"D{d:02}.png"
                    page.save(path)
                    files[path.name]=sha(path)
                stream.stdin.write(page.tobytes())
            print("Video D",d,flush=True)
        stream.stdin.close()
        if stream.wait():raise ValueError("Movie failed")
    meta=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=width,height,duration,nb_read_frames,avg_frame_rate","-of","json",str(file)]))["streams"][0]
    if (int(meta["nb_read_frames"])!=len(book)*90 or meta["width"]!=1920 or meta["height"]!=1080
            or meta["avg_frame_rate"]!="30/1" or float(meta["duration"])!=len(book)*3):
        raise ValueError("Incomplete footage")
    path=target/"transitions.npy"
    np.save(path,deltas)
    motion=dict(all=summary(deltas),seam=summary(deltas[:,[-1]]),before=smoothness(src),after=smoothness(model))
    print("motion",motion["all"],motion["seam"],flush=True)
    files[path.name]=sha(path)
    files[file.name]=sha(file)
    save(target/"video.json",dict(files=files,chapters=book,motion=motion,stream=meta,reference=sha(orig),model=sha(model/"result.json")))
    print(name,meta,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("batch","model","patch","output"):parser.add_argument(key)
    args=parser.parse_args()
    throttle(2)
    movie(args.batch,*(output_folder(key,"chariot_archer") for key in (args.model,args.patch,args.output)))