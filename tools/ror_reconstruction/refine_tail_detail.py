"""Show what each recording contributes and compare a synchronous crop from actual GLB playback."""
import argparse
import json
import subprocess
import numpy as np
from PIL import Image,ImageDraw

from night_hull import native
from night_review import font,playback
from night_worker import save,sha,throttle
from refine_actions import Clip
from refine_asset_diagnose import entries,load_export
from refine_silhouette_review import read,frames,encoder_environment
from refine_source import ROOT,ASSETS,output_folder,discover

VIEWS=(0,16,31,1,15,17,3,29)
BACKGROUND="#101721"
LINE="#334254"
TEXT="#f2f5fc"
DIM="#aabacf"
HIGHLIGHT="#52ddc6"
AMBER="#eec486"
PANELS=(32,656,1280)


def poster(items,d,t,mode):
    page=Image.new("RGB",(1920,1080),BACKGROUND)
    pen=ImageDraw.Draw(page)
    source=mode=="observe"
    title="Что видно в других действиях" if source else "Колесница  /  хвост и упряжь"
    pen.text((32,25),title,TEXT,font=font(39,True))
    pen.text((1885,30),f"D{d:02}     /     {t+1:02} из 45",DIM,font=font(30,True),anchor="ra")
    pen.line((32,95,1887,95),LINE,width=3)
    pen.line((32,95,32+1855*(t+1)/45,95),HIGHLIGHT,width=3)
    captions=("Ожидание","Атака","Ходьба") if source else ("Исходный спрайт","До","После")
    for x,label,im in zip(PANELS,captions,items,strict=True):
        pen.text((x,119),label,HIGHLIGHT if label=="После" else TEXT,font=font(31,True))
        pen.rectangle((x,175,x+607,958),fill="#536679")
        if im.size!=(152,196):raise ValueError("Unexpected crop")
        im=im.resize((608,784),Image.Resampling.NEAREST)
        page.paste(im,(x,175),im)
    if source:
        notes=("Три исходные записи игры","Порядок кадров сохранён. Действия показаны по номеру фазы.")
    else:
        notes=("Ходьба  /  единая модель","Один масштаб и ракурс во всех колонках. Увеличение в 4 раза.")
    pen.text((32,990),notes[0],AMBER,font=font(26,True))
    pen.text((1887,992),notes[1],DIM,font=font(24),anchor="ra")
    return page


def movie(batch,catalog,model,brush,target):
    name="chariot"
    unit=discover(ASSETS)[name]
    row=next(r for r in entries(batch)[1] if r[0]==name)
    seq,before,scores,orig=load_export(row,unit)
    info=read(model/"result.json")
    data=np.asarray(read(model/"scores.json")["values"])
    if (info["source"]!=row[-1] or info["brush"]!=sha(brush/"fit.json")
            or any(sha(model/f)!=h for f,h in info["files"].items())
            or not np.array_equal(data[:,:,0],scores)):raise ValueError("Unexpected source")
    after=playback(model/"walk.glb")
    records=read(output_folder(catalog,"actions")/"catalog.json")["files"]
    other=[Clip(next(a for a in records if a["name"]==name and a["action"]==key),unit) for key in ("idle","attack")]
    for clip in other:
        if clip.row["sha256"]!=read(brush/"fit.json")["additional"][clip.row["action"]]["sha256"]:
            raise ValueError("Source action mismatch")
    lib=native(ROOT)
    target.mkdir(exist_ok=False,parents=True)
    file=target/"detail.mp4"
    cmd=["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080",
         "-r","15","-i","-","-an","-filter_threads","1","-vf","fps=30","-c:v","h264_nvenc",
         "-g","90","-forced-idr","1","-force_key_frames","expr:gte(t,n_forced*3)","-preset","p4","-tune","hq",
         "-rc","vbr","-cq","13","-b:v","0","-pix_fmt","yuv420p","-movflags","+faststart",str(file)]
    x,y=np.int32(np.array(seq.orbit.anchor)+.5)-[76,157]
    book=[]
    files={}
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,env=encoder_environment()) as stream:
        for d in VIEWS:
            images,_=frames(lib,seq,(before,after),d,data)
            for mode in (["observe","compare"] if d in (0,16) else ["compare"]):
                book.append(dict(view=d,start=len(book)*3,mode=mode))
                for t,pic in enumerate(images):
                    block=[im.crop((x,y,x+152,y+196)) for im in pic]
                    if mode=="observe":block=[c.crop(d,t,(-76,-157),(152,196)) for c in other]+[block[0]]
                    page=poster(block,d,t,mode)
                    if t==(27 if d==16 else 5):
                        path=target/f"{mode}_{d:02}.png"
                        page.save(path)
                        files[path.name]=sha(path)
                    stream.stdin.write(page.tobytes())
        stream.stdin.close()
        if stream.wait():raise ValueError("Movie failed")
    meta=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=width,height,duration,nb_read_frames,avg_frame_rate","-of","json",str(file)]))["streams"][0]
    if (int(meta["nb_read_frames"])!=len(book)*90 or meta["width"]!=1920 or meta["height"]!=1080
            or meta["avg_frame_rate"]!="30/1" or float(meta["duration"])!=len(book)*3):
        raise ValueError("Incomplete footage")
    files[file.name]=sha(file)
    save(target/"video.json",dict(files=files,chapters=book,stream=meta,reference=sha(orig),model=sha(model/"result.json")))
    print(name,meta,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("batch","catalog","model","brush","output"):parser.add_argument(key)
    args=parser.parse_args()
    throttle(2)
    movie(args.batch,args.catalog,*(output_folder(key,"chariot") for key in (args.model,args.brush,args.output)))