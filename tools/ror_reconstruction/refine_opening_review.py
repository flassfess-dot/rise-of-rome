"""Audit rendered alpha changes across the cycle and show actual close-ups of the cart."""
import argparse
import json
import subprocess

import numpy as np
from PIL import Image,ImageDraw

from night_hull import native
from night_review import font,pairs,playback
from night_worker import save,sha,throttle
from refine_highlights import encoder_environment
from refine_source import ROOT,ASSETS,PixelCentre,discover,output_folder
from refine_suite import verified


def frame(images,d,p,period,scores,counts):
    out=Image.new("RGB",(1440,720),"#0d1620")
    pen=ImageDraw.Draw(out)
    pen.text((30,18),"Проёмы в кузове колесницы",font=font(29,True),fill="#f3f6fa")
    pen.text((1410,23),f"D{d:02}    /    Фаза {p+1:02} из {period}    /    10 фаз в секунду",font=font(21),fill="#b1c9df",anchor="ra")
    pen.line((30,60,1410,60),fill="#3e556b")
    crop=(154,173,298,249)
    # Keep one fixed framing for the entire view, including the 3x enlargement.
    view=(32,62,420,358)
    for i,src in enumerate(images):
        x=240+480*i
        color=["#f1f5f8","#f4bf80","#79e7c2"][i]
        label=["Оригинал","До","После"][i]
        if i:label+=f"    {scores[i-1]:.2%}".replace(".",",")
        pen.text((x,88),label,fill=color,font=font(23,True),anchor="mm")
        if i:pen.line((x-240,78,x-240,664),fill="#2b4053")
        body=src.crop(view)
        origin=(x-body.width//2,108)
        out.paste(body,origin,body)
        u=origin[0]-view[0]
        v=origin[1]-view[1]
        l,t,r,b=crop
        pen.rectangle((u+l-2,v+t-2,u+r+1,v+b+1),outline="#88aec4")
        # A lighter backdrop makes genuine holes and transparent gaps legible.
        pic=src.crop(crop).resize((432,228),Image.Resampling.NEAREST)
        pen.rectangle((x-216,421,x+215,648),fill="#60849a")
        out.paste(pic,(x-216,421),pic)
    pen.line((30,666,1410,666),fill="#34495c")
    pen.text((30,693),"Крупный план ×3    /    Голубой фон виден в просветах",font=font(19),fill="#c7d7e5",anchor="lm")
    pen.text((1408,693),f'Исправлено пикселей    {counts[0]}       Новых расхождений    {counts[1]}',
             font=font(19,True),fill="#dbe7f3",anchor="rm")
    return out


def evaluate(images):
    reference,old,new=[np.asarray(a.getchannel("A"))>127 for a in images]
    bad=reference!=old
    now=reference!=new
    repaired=bad&~now
    additional=~bad&now
    return [int(repaired.sum()),int(additional.sum()),int((repaired&old).sum()),int((additional&old).sum())],[
        (reference&f).sum()/(reference|f).sum() for f in (old,new)]


def compare(parent,version,title):
    name="chariot_archer"
    dest=output_folder(title,name)
    if dest.exists():raise FileExistsError(dest)
    seq=PixelCentre(discover(ASSETS)[name])
    lib=native(ROOT)
    models=[]
    scores=[]
    hashes=[]
    for src in [output_folder(parent,name),output_folder(version,name)]:
        if not verified(src):raise ValueError("Invalid source")
        record=json.loads((src/"report.json").read_bytes())
        if record["registration"]!=json.loads(json.dumps(seq.manifest())) or record["angle"]!=30:
            raise ValueError("Incompatible registration")
        scores.append(np.asarray(json.loads((src/"scores.json").read_bytes())["values"])[:,:,1,0])
        models.append(playback(src/"walk.glb"))
        hashes.append(sha(src/"walk.glb"))
    dest.mkdir(parents=True)
    views=[8,7,9,6]
    n=seq.period*len(views)*3
    out=dest/"compare.mp4"
    tmp=dest/"compare.build.mp4"
    cmd=["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1440x720",
         "-r","10","-i","-","-an","-filter_threads","1","-vf","fps=30","-c:v","h264_nvenc",
         "-preset","p4","-tune","hq","-rc","vbr","-cq","15","-b:v","0","-pix_fmt","yuv420p",
         "-movflags","+faststart",str(tmp)]
    rows=np.zeros((32,seq.period,4),int)
    def loop(d):
        both=[pairs(lib,seq,model,30,d) for model in models]
        for p,((src,a),(_,b)) in enumerate(zip(*both,strict=True)):
            images=[src,a,b]
            counts,iou=evaluate(images)
            expected=[float(s[d,p]) for s in scores]
            if not np.allclose(iou,expected,rtol=0.,atol=1.e-7):raise ValueError("Changed projection")
            rows[d,p]=counts
            if d in views:
                pic=frame(images,d,p,seq.period,iou,counts)
                if p==5:pic.save(dest/f"D{d:02}.png")
                stream.stdin.write(pic.tobytes())
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,env=encoder_environment()) as stream:
        for d in views:loop(d)
        stream.stdin.close()
        if stream.wait():raise ValueError("Cannot encode")
    count=int(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=nb_read_frames","-of","csv=p=0",str(tmp)],text=True))
    if count!=n:raise ValueError("Missing frames")
    tmp.replace(out)
    print("Encoded",n,"frames",flush=True)
    for d in range(32):
        if d not in views:loop(d)
    overall=rows.sum((0,1)).tolist()
    save(dest/"compare.json",dict(name=name,views=views,frames=n,fps=30,period=seq.period,
         sha256=sha(out),sources=hashes,fields=["fixed","added","extra_removed","source_lost"],
         examples={str(d):sha(dest/f"D{d:02}.png") for d in views},
         totals=overall,values=rows.tolist(),means=[float(s.mean()) for s in scores]))
    print(out,overall,rows[8,5].tolist(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("parent")
    parser.add_argument("version")
    parser.add_argument("title")
    throttle(1)
    compare(**vars(parser.parse_args()))