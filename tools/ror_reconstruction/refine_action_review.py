"""Show the shared rigid animation on the original framing and from a second camera."""
import argparse
import json
import subprocess

import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as ndi

from night_hull import native,render
from night_review import font
from night_worker import save,sha,throttle
from refine_action_export import load_body,NAMES
from refine_action_fusion import read
from refine_action_track import ACTIONS
from refine_cabin_review import projection
from refine_cart_palette_review import BG,WHITE,MUTED,GREEN,AMBER
from refine_highlights import encoder_environment
from refine_source import ROOT,output_folder
from refine_woodwork import CARTS

VIEWS=(0,8,24,2)
CAPTIONS=dict(walk="Ходьба",idle="Покой",attack="Атака",death="Начало падения")
UNITS=dict(chariot_archer="С лучником",chariot="Обычная",scythed_chariot="Серпоносная")


def inputs(folder):
    record=read(folder/"body.json")
    if any(sha(folder/f)!=h for f,h in record["files"].items()):raise ValueError("Check movie source")
    src=output_folder(record["input"],record["name"])
    data=read(folder/"sources.json")
    if (sha(src/"cameras.npz")!=data["cameras"] or
            any(sha(src/(k+".npy"))!=data["files"][k]["crop"] for k in ACTIONS)):
        raise ValueError("Changed source crop")
    with np.load(src/"cameras.npz") as geom:
        basis=geom["basis"]
        offset=geom["offset"]
    frames={key:np.load(src/(key+".npy"),mmap_mode="r") for key in ACTIONS}
    return record,load_body(folder),frames,basis,offset


def panels(lib,entry,d,action,p):
    record,(v,f,u,tex,tracks),images,basis,offset=entry
    cart=CARTS[record["name"]]
    game=images[action][d,p]
    n=len(game)
    _,t,r=tracks[NAMES[action]]
    pos=(v@r[p].T+t[p])/record["scale"]
    # Leave all three registered panels on the same pixel grid.
    q=pos@basis[d].T
    q[:,:2]-=offset[d]+.5
    current=render(lib,q,f,u,tex,n)
    mask=current[:,:,3]>127
    edge=ndi.binary_dilation(mask)^mask
    outline=game.copy()
    outline[edge]=[83,246,216,255]
    def zoom(image,aa=False):
        h=112 if record["name"]=="chariot_archer" else 94
        if q[:,0].min()<2. or q[:,0].max()>n-3. or np.max(abs(q[:,1]-n//2))>h-2.:
            raise ValueError(f"Clipped body in {d}/{action}/{p}")
        crop=(0,n//2-h,n,n//2+h)
        mode=Image.Resampling.LANCZOS if aa else Image.Resampling.NEAREST
        return Image.fromarray(image).crop(crop).resize((round(n*141/h),282),mode)
    center=[0.,(cart.front+cart.end)*.5,cart.z+(49. if record['name']=='chariot_archer' else 24.)]
    view=(pos-center)@projection(248.+.25*((d*11.25+180.)%360.-180.),53.).T
    view[:,:2]=view[:,:2]*2.65+[380.,282.]
    if view[:,:2].min()<3. or np.any(view[:,:2].max(0)>[757.,561.]):raise ValueError("Clipped detail")
    fresh=Image.fromarray(render(lib,view,f,u,tex,760)).crop((0,0,760,564))
    return zoom(game),zoom(outline),zoom(current,True),fresh.resize((380,282),Image.Resampling.LANCZOS)


def layout(d,action,entries):
    sheet=Image.new("RGB",(1920,1080),BG)
    pen=ImageDraw.Draw(sheet)
    pen.text((28,17),"Движение рамы и кузова",font=font(32,True),fill=WHITE)
    pen.line((28,66,1890,66),fill="#3e5466",width=2)
    for i,tag in enumerate(["Спрайт игры","Контур 3D на спрайте","Кузов отдельно","Вид сверху"]):
        pen.text((491+401*i,101),tag,font=font(24,True),fill=GREEN if i==1 else WHITE,anchor="mm")
        pen.line((291+401*i,83,291+401*i,1014),fill="#2c4858")
    pen.text((680,37),CAPTIONS[action],font=font(27,True),fill=AMBER,anchor="lm")
    pen.text((1092,37),f"Ракурс D{d:02}"+("   ·   контрольный" if d%4==2 else ""),
             font=font(22),fill=MUTED,anchor="lm")
    for j,(key,label) in enumerate(UNITS.items()):
        y=128+j*296
        if j:pen.line((25,y-7,1892,y-7),fill="#304957")
        pen.text((24,y+91),label,font=font(28,True),fill=WHITE)
        nodes=len(entries[key][0]["parts"])
        pen.text((25,y+140),"Кузов в сборе",font=font(22),fill=MUTED)
        pen.text((25,y+172),"3 детали" if nodes==3 else "6 деталей",font=font(22),fill=MUTED)
    text=("Показаны 9 из 45 фаз падения. Дальше отслеживание теряет точность. Показ замедлен до 3 фаз в секунду."
          if action=="death" else "На видео 15 фаз в секунду. В файле GLB сохранены исходные интервалы игры.")
    pen.text((26,1042),text,font=font(19),fill=MUTED)
    pen.text((1890,1042),"Контур включает закрытые части кузова.",font=font(19),fill=GREEN,anchor="ra")
    return sheet


def film(edition):
    folder=output_folder(edition,"chariot").parent
    target=folder/"actions.mp4"
    if target.exists():raise FileExistsError(target)
    entries={k:inputs(folder/k) for k in UNITS}
    lib=native(ROOT)
    pending=folder/"actions.build.mp4"
    cmd=["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080",
         "-r","15","-i","-","-an","-filter_threads","1","-vf","fps=30","-c:v","h264_nvenc",
         "-g","90","-forced-idr","1","-force_key_frames","expr:gte(t,n_forced*3)","-preset","p4","-tune","hq",
         "-rc","vbr","-cq","14","-b:v","0","-pix_fmt","yuv420p","-movflags","+faststart",str(pending)]
    files={}
    chapters=[]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,env=encoder_environment()) as stream:
        for d in VIEWS:
            for action in ACTIONS:
                count=9 if action=="death" else 45
                if any(e[0]["motion"][action]["frames"]!=count for e in entries.values()):
                    raise ValueError("Check evidence cutoff")
                chapters.append(dict(view=d,clip=action,start=len(chapters)*3,frames=count))
                page=layout(d,action,entries)
                for p in range(count):
                    pic=page.copy()
                    pen=ImageDraw.Draw(pic)
                    pen.text((1880,38),f"Фаза {p+1:02} из {count}",font=font(24),fill=WHITE,anchor="rm")
                    for j,entry in enumerate(entries.values()):
                        for i,im in enumerate(panels(lib,entry,d,action,p)):
                            pic.paste(im,(491+401*i-im.width//2,128+296*j),im)
                    if p==(8 if action=="death" else 18):
                        file=folder/f"{action}{d:02}.png"
                        pic.save(file)
                        files[file.name]=sha(file)
                    block=pic.tobytes()
                    for _ in range(45//count):stream.stdin.write(block)
                print("Body motion",d,action,flush=True)
        stream.stdin.close()
        if stream.wait():raise ValueError("Encoding failed")
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=width,height,duration,nb_read_frames,avg_frame_rate","-of","json",str(pending)]))["streams"][0]
    if (int(info["nb_read_frames"])!=1440 or float(info["duration"])!=48. or info["width"]!=1920
            or info["height"]!=1080 or info["avg_frame_rate"]!="30/1"):raise ValueError(info)
    pending.replace(target)
    files[target.name]=sha(target)
    save(folder/"actions.json",dict(files=files,chapters=chapters,stream=info,
                                  checks={n:sha(folder/n/"body.json") for n in UNITS}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("edition")
    args=parser.parse_args()
    throttle(2)
    film(args.edition)