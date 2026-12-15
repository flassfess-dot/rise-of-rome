"""Show an entire turn on each side with the original profile and two reimported rigs."""
import argparse
import json
import subprocess
import numpy as np
from PIL import Image,ImageDraw

from night_hull import native
from night_review import font,pairs,playback
from night_worker import save,sha,throttle
from refine_highlights import encoder_environment,reel_name
from refine_source import ROOT,ASSETS,PixelCentre,discover,output_folder
from refine_suite import verified
from refine_wheels import AXLES,observations,periodic,verify_rotation


def focus(name,orbit,d):
    x,y,z,r,_,_=AXLES[name]
    a=orbit.basis(d,30)
    side=1 if a[2,0]>0 else -1
    u,v=np.rint(a[:2]@np.array([x*side,y,z])+orbit.anchor).astype(int)
    pad=int(r+14)
    return u-pad,v-pad,u+pad,v+pad


def frame(images,d,p,seq,values,count):
    im=Image.new("RGB",(1440,640),"#0d1620")
    pen=ImageDraw.Draw(im)
    pen.text((28,20),f"Колесо крупным планом   /   {count} спиц","#eef3f6",font(27,True))
    pen.text((1412,24),f"D{d:02}     /     Фаза {p+1:02} из {seq.period}     /     10 фаз в секунду","#abd3e4",font(21),anchor="ra")
    pen.line((28,67,1412,67),"#344353")
    region=focus(seq.unit.name,seq.orbit,d)
    for i,img in enumerate(images):
        center=240+480*i
        pic=img.crop(region).resize((456,456),Image.Resampling.BICUBIC)
        im.paste(pic,(center-228,82),pic)
        pen.text((center,565),["Оригинал","До","После"][i],["#eef3f6","#ffbf78","#7ee7c0"][i],font(24,True),anchor="mm")
        note=f"Покрытие в боковых видах   {100*values[i]:.2f}%".replace(".",",")
        pen.text((center,605),note,"#bbccda",font(19),anchor="mm")
        if i:pen.line((center-240,86,center-240,615),"#283948")
    return im


def film(name,before,after,title):
    root=ROOT/"experiments"
    out=root/(reel_name(title,False)+".mp4")
    if out.exists():raise FileExistsError(out)
    tmp=out.with_suffix(".build.mp4")
    seq=PixelCentre(discover(ASSETS)[name])
    original=periodic(observations(seq))
    values=[float(np.mean(original["coverage"]))]
    sources=[]
    clips=[]
    for version in (before,after):
        src=output_folder(version,name)
        if not verified(src):raise ValueError("Invalid source")
        record=json.loads((src/"report.json").read_bytes())
        if record["angle"]!=30 or record["registration"]!=json.loads(json.dumps(seq.manifest())):
            raise ValueError("Camera mismatch")
        data=json.loads((src/"wheels.json").read_bytes())
        current=periodic(verify_rotation(seq,src))
        if (original!=data["source"] or current!=data["refined"] or
                current["spokes"]!=original["spokes"]):raise ValueError("Profile mismatch")
        values.append(float(np.mean(current["coverage"])))
        sources.append(record["hashes"]["walk.glb"])
        clips.append(playback(src/"walk.glb"))
    views=[0,31,2,16,15,18]
    n=seq.period*len(views)*3
    cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1440x640",
         "-r","10","-i","-","-an","-filter_threads","1","-vf","fps=30","-c:v","h264_nvenc",
         "-preset","p4","-tune","hq","-rc","vbr","-cq","15","-b:v","0","-pix_fmt","yuv420p",
         "-movflags","+faststart",str(tmp)]
    lib=native(ROOT)
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,env=encoder_environment()) as stream:
        for d in views:
            both=[pairs(lib,seq,model,30,d) for model in clips]
            for p,((src,a),(_,b)) in enumerate(zip(*both,strict=True)):
                pic=frame([src,a,b],d,p,seq,values,original["spokes"])
                stream.stdin.write(pic.tobytes())
        stream.stdin.close()
        if stream.wait():raise RuntimeError("Encoder failed")
    count=int(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=nb_read_frames","-of","csv=p=0",str(tmp)],text=True))
    if count!=n:raise ValueError("Missing frames")
    tmp.replace(out)
    save(out.with_suffix(".json"),dict(name=name,views=views,frames=n,fps=30,period=seq.period,
         sha256=sha(out),sources=sources,spokes=original["spokes"],coverage=values))
    print(out,n,values,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("name",choices=AXLES)
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("title")
    throttle(2)
    film(**vars(parser.parse_args()))