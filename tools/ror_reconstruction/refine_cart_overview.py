"""One side-by-side overview of the complete vehicles, including hooves and wheels."""
import argparse
import json
import subprocess

import numpy as np
from PIL import Image,ImageDraw

from night_hull import native,render
from night_review import font,playback
from night_worker import save,sha,throttle
from refine_cart_gallery import UNITS
from refine_highlights import encoder_environment
from refine_source import ASSETS,ROOT,PixelCentre,discover,output_folder
from refine_suite import verified


VIEWS=[0,16,24,8,4,20,12,28]
BG="#0e1824"
WHITE="#edf5fd"
MUTED="#afc7dc"
GREEN="#77e6c6"


def field(seq,track,d):
    """Leave a constant scale and centre throughout the step, shared by both rows."""
    points,f,uv,rgb,_=track
    o=seq.orbit
    projected=np.einsum("tvk,jk->tvj",points/o.meters_per_pixel,o.basis(d,30))
    projected[:,:,:2]+=o.anchor
    original=[seq.frame(d,p) for p in range(seq.period)]
    boxes=np.array([im.getbbox() for im in original])
    lo=np.minimum(boxes[:,:2].min(0),np.floor(projected[:,:,:2].min((0,1))))-5
    hi=np.maximum(boxes[:,2:].max(0),np.ceil(projected[:,:,:2].max((0,1)))+1)+5
    w,h=(hi-lo).astype(int)
    factor=min(590./w,398./h)
    dims=int(round(w*factor)),int(round(h*factor))
    box=tuple(np.r_[lo,hi].astype(int))
    projected[:,:,:2]=(projected[:,:,:2]-lo+.5)*2.-.5
    def images(lib,p):
        picture=render(lib,np.ascontiguousarray(projected[p]),f,uv,rgb,2*max(w,h))
        obj=Image.fromarray(picture).crop((0,0,2*w,2*h))
        return [im.resize(dims,Image.Resampling.LANCZOS) for im in (original[p].crop(box),obj)]
    return images


def overview(version,out,archer=None,painted=False,reuse=None):
    if reuse and (not painted or not archer or reuse==out):
        raise ValueError("Reuse needs a separate earlier painted edition and an explicit archer")
    base=output_folder(out,"chariot").parent
    target=base/"overview.mp4"
    if target.exists():raise FileExistsError(target)
    lib=native(ROOT)
    units=discover(ASSETS)
    data=[]
    source={}
    for name in UNITS:
        src=output_folder(archer if name=="chariot_archer" and archer else version,name)
        if not verified(src):raise ValueError(name)
        path=src/"walk.glb"
        if painted:
            from refine_cart_palette_review import load_item
            folder=output_folder(reuse,name) if reuse and name!="chariot_archer" else base/name
            seq,track,atlas,_,info,_=load_item(folder,units[name])
            if info["rig"]!=src.parent.name or info["geometry"]!=sha(path):
                raise ValueError("Wrong pose for the updated atlas")
            track=(*track[:3],atlas,track[4])
            source[name]=[info["geometry"],info["files"]["assembly.glb"]]
        else:
            parts=json.loads((base/name/"parts.json").read_bytes())
            if parts["source"]!=sha(path) or parts["output"]!=sha(base/name/"assembly.glb"):
                raise ValueError("Check assembly")
            source[name]=[parts["source"],parts["output"]]
            seq=PixelCentre(units[name])
            track=playback(path)
        score=np.asarray(json.loads((src/"scores.json").read_bytes())["values"])[:,:,1,0]
        if seq.period!=45 or len(track[0])!=45 or score.shape!=(32,45):raise ValueError("Check period")
        data.append((seq,track,score))
    pending=base/"overview.build.mp4"
    cmd=["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080",
         "-r","15","-i","-","-an","-filter_threads","1","-vf","fps=30","-c:v","h264_nvenc",
         "-preset","p4","-tune","hq","-rc","vbr","-cq","15","-b:v","0","-pix_fmt","yuv420p",
         "-movflags","+faststart",str(pending)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,env=encoder_environment()) as stream:
        for index,d in enumerate(VIEWS):
            views=[field(seq,track,d) for seq,track,score in data]
            plate=Image.new("RGB",(1920,1080),BG)
            pen=ImageDraw.Draw(plate)
            pen.text((30,18),"Колесницы в движении",font=font(32,True),fill=WHITE)
            for x in (640,1280):pen.line((x,80,x,1056),fill="#2c4458",width=2)
            pen.line((28,540,1892,540),fill="#375168",width=2)
            pen.line((28,66,1892,66),fill="#375168",width=2)
            for i,(_,_,score) in enumerate(data):
                cx=320+640*i
                pen.text((cx,88),list(UNITS.values())[i],fill=WHITE,font=font(26,True),anchor="mm")
                pen.text((cx,119),"Оригинал",fill=MUTED,font=font(23),anchor="mm")
                pen.text((cx,569),"3D-модель",fill=GREEN,font=font(24,True),anchor="mm")
                quality=f"{score[d].mean():.2%}".replace(".",",")
                pen.text((cx,1023),"Силуэт за 45 фаз   "+quality,fill=MUTED,font=font(22),anchor="mm")
            for p in range(45):
                pic=plate.copy()
                pen=ImageDraw.Draw(pic)
                caption=f"Ракурс {index+1} из 8     /     D{d:02}     /     Фаза {p+1:02} из 45"
                pen.text((1888,36),caption,anchor="rm",fill=MUTED,font=font(24))
                pen.line((28,1061,1892,1061),fill="#283f53",width=4)
                pen.line((28,1061,28+round(1864*(p+1)/45),1061),fill=GREEN,width=4)
                for i,view in enumerate(views):
                    for y,im in zip((338,790),view(lib,p)):
                        pic.paste(im,(320+640*i-im.width//2,y-im.height//2),im)
                stream.stdin.write(pic.tobytes())
                if p==5 and index==0:pic.save(base/"overview.png")
            print("full",d,flush=True)
        stream.stdin.close()
        if stream.wait():raise ValueError("Overview encoding failed")
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=width,height,duration,nb_read_frames,avg_frame_rate","-of","json",str(pending)]))["streams"][0]
    if (int(info["nb_read_frames"])!=720 or float(info["duration"])!=24. or info["width"]!=1920
            or info["height"]!=1080 or info["avg_frame_rate"]!="30/1"):raise ValueError(info)
    pending.replace(target)
    save(base/"overview.json",dict(files={key:sha(base/key) for key in ["overview.mp4","overview.png"]},
                                   sources=source,views=VIEWS,period=45,stream=info,
                                   **(dict(reuse=reuse) if reuse else {})))
    print(target,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("version")
    parser.add_argument("output")
    parser.add_argument("--archer",help="Optional alternate checked version of chariot_archer")
    parser.add_argument("--painted",action="store_true",help="Render the colour atlas from the checked final assemblies")
    parser.add_argument("--reuse",help="Read only the two unchanged carts from this earlier painted edition")
    args=parser.parse_args()
    throttle(2)
    overview(args.version,args.output,args.archer,args.painted,args.reuse)