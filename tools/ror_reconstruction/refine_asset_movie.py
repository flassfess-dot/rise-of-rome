"""Condensed loss-map review. Play one full cycle of the most difficult view of each unit."""
import argparse
import json
import subprocess

from PIL import Image,ImageDraw

from night_review import font
from night_worker import save,sha,throttle
from refine_asset_diagnose import COLOURS
from refine_highlights import encoder_environment
from refine_source import output_folder

BG="#0e1824"
WHITE="#edf5fd"
MUTED="#aac1d6"
TEAL="#7ce7c9"


def percent(r):
    return f"{100*r:.2f}%".replace(".",",")


def cells(page,view,p):
    w,h,c=view["width"],view["height"],view["columns"]
    for i in range(3):
        x,y=(3*(p%c)+i)*w,(p//c)*h
        yield page.crop((x,y,x+w,y+h))


def plate(row,view,i,count):
    d,p=row["worst"]
    canvas=Image.new("RGB",(1920,1080),BG)
    pen=ImageDraw.Draw(canvas)
    pen.text((40,26),row["title"],font=font(42,True),fill=WHITE)
    pen.text((1874,48),f"Модель {i+1:02} / {count:02}      ·      Ракурс D{d:02}",anchor="rm",font=font(27),fill=MUTED)
    text=f'Среднее по 32 ракурсам   {percent(row["mean"])}        Минимум   {percent(row["minimum"])}        Фаза с минимумом   {p+1:02}'
    pen.text((42,92),text,font=font(25),fill=MUTED)
    pen.line((40,145,1880,145),fill="#3e546b",width=2)
    for x in [640,1280]:pen.line((x,160,x,855),fill="#2c4257",width=2)
    for x,label,ink in [(320,"Оригинал",WHITE),(960,"3D-модель",TEAL),(1600,"Разница силуэтов",WHITE)]:
        pen.text((x,190),label,font=font(30,True),anchor="mm",fill=ink)
    pen.line((40,868,1880,868),fill="#3e546b",width=2)
    pen.text((40,980),"Розовые точки входят в ошибку. Для них при поиске глубины минимум три других ракурса показывают фон.",
             font=font(23),fill=MUTED)
    pen.line((40,1042,1880,1042),fill="#344958",width=5)
    w,h=view["width"],view["height"]
    factor=min(590./w,602./h)
    return canvas,(int(round(w*factor)),int(round(h*factor)))


def frame(fixed,dims,view,page,p,stop):
    common,lost,extra,three,six,error=view["frames"][p]
    pic=fixed.copy()
    pen=ImageDraw.Draw(pic)
    for x,im in zip((320,960,1600),cells(page,view,p)):
        pic.paste(im.resize(dims,Image.Resampling.NEAREST),(x-dims[0]//2,539-dims[1]//2))
    n=len(view["frames"])
    label=f"Фаза {p+1:02} / {n:02}"
    if stop:label+="   ·   Минимум"
    pen.text((40,919),label,font=font(26,True),fill="#ffcc84" if stop else WHITE,anchor="lm")
    pen.text((428,919),"Силуэт  "+percent(common/(common+lost+extra)),font=font(27,True),fill=TEAL,anchor="lm")
    for x,k,title,count in [(787,2,"Недостаёт",lost-three),(1151,4,"Спорные",three),(1500,3,"Лишние",extra)]:
        pen.rounded_rectangle((x,908,x+22,930),radius=4,fill=tuple(COLOURS[k].tolist()))
        pen.text((x+38,919),title+"  "+str(count),font=font(26),fill=WHITE,anchor="lm")
    pen.line((40,1042,40+round(1840*(p+1)/n),1042),fill=TEAL,width=5)
    return pic


def film(out,preview=False):
    base=output_folder(out,"index").parent
    stem="preview" if preview else "index"
    record=json.loads((base/(stem+".json")).read_bytes())
    if any(sha(base/file)!=digest for file,digest in record["files"].items()):
        raise ValueError("Gallery changed")
    path=base/("preview.mp4" if preview else "review.mp4")
    pending=path.with_suffix(".build.mp4")
    if path.exists():raise FileExistsError(path)
    rows=record["units"]
    cmd=["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080",
         "-r","15","-i","-","-an","-filter_threads","1","-vf","fps=30","-c:v","h264_nvenc",
         "-g","30","-forced-idr","1","-force_key_frames","expr:gte(t,n_forced)","-preset","p4","-tune","hq",
         "-rc","vbr","-cq","15","-b:v","0","-pix_fmt","yuv420p","-movflags","+faststart",str(pending)]
    chapters=[]
    frames=0
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,env=encoder_environment()) as stream:
        for i,row in enumerate(rows):
            folder=output_folder(row.get("pages",out),row["name"])
            if sha(folder/"audit.json")!=row["audit"]:raise ValueError("Check surface audit")
            d,p=row["worst"]
            view=json.loads((folder/"audit.json").read_bytes())["views"][d]
            sheet=folder/f"D{d:02}.webp"
            if sha(sheet)!=view["sha256"]:raise ValueError("Image changed")
            fixed,dims=plate(row,view,i,len(rows))
            n=len(view["frames"])
            if n!=row["period"] or n%15:raise ValueError("Unexpected cycle")
            chapters.append(dict(name=row["name"],view=d,phase=p+1,start=frames//15,hold=(frames+n)//15))
            with Image.open(sheet) as page:
                for t in range(n):
                    stream.stdin.write(frame(fixed,dims,view,page,t,False).tobytes())
                still=frame(fixed,dims,view,page,p,True)
                if i==0:still.save(path.with_suffix(".png"))
                buf=still.tobytes()
                for _ in range(15):stream.stdin.write(buf)
            frames+=n+15
            print("review",row["name"],frames,flush=True)
        stream.stdin.close()
        if stream.wait():raise ValueError("Encoding failed")
    probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-count_frames",
        "-show_entries","stream=width,height,duration,nb_read_frames,avg_frame_rate","-of","json",str(pending)]))["streams"][0]
    if (int(probe["nb_read_frames"])!=2*frames or float(probe["duration"])!=frames/15 or probe["width"]!=1920
            or probe["height"]!=1080 or probe["avg_frame_rate"]!="30/1"):raise ValueError(probe)
    pending.replace(path)
    save(path.with_suffix(".video.json"),dict(source=sha(base/(stem+".json")),chapters=chapters,video=sha(path),stream=probe))
    print(path,probe,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--preview",action="store_true")
    args=parser.parse_args()
    throttle(2)
    film(args.out,args.preview)