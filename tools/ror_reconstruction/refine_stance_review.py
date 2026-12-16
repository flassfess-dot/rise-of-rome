"""Show the planted stance at source resolution and score a fixed registered crop of both rigs."""
import argparse
import csv
import json
import subprocess

import numpy as np
from PIL import Image,ImageDraw

from night_hull import native
from night_review import font,pairs,playback
from night_worker import sha,save,throttle
from refine_cart_angles import read
from refine_export import metrics
from refine_source import discover,ASSETS,PixelCentre,output_folder,ROOT
from refine_suite import verified


VIEWS=(24,25,26,27,28,21,22,23)
FOCUS=(-4.,43.,88.)
WIDTH,HEIGHT=1440,652


def aligned(orbit,direction,frame):
    """Use exactly the same camera centre in all three columns. No per-image optimisation."""
    x,y=np.rint(orbit.basis(direction,30)[:2]@FOCUS+orbit.anchor).astype(int)
    return frame.crop((x-54,y-59,x+54,y+59))


def errors(frames):
    # The central 74 x 90 source pixels cover the boots, deck and lower tunic.
    rgb=np.stack([np.asarray(item)[14:104,17:91] for item in frames])
    joint=np.all(rgb[:,:,:,3]>127,axis=0)
    if joint.sum()<.7*joint.size:raise ValueError("Check registered crop")
    colours=rgb[:,joint,:3].astype(float)
    return np.abs(colours[1:]-colours[0]).mean((1,2)),int(joint.sum())


def panel(crops,d,p,score):
    frame=Image.new("RGB",(WIDTH,HEIGHT),"#0d1926")
    pen=ImageDraw.Draw(frame)
    pen.text((23,13),"Возница   /   Положение ног и подол",font=font(27,True),fill="#f3f5fb")
    pen.text((1416,17),f"D{d:02}    /    Фаза {p+1:02} из 45",font=font(20),fill="#b1c9df",anchor="ra")
    pen.line((23,57,1416,57),fill="#436075")
    labels=["Оригинал","До правки","После правки"]
    inks=["#f3f5fb","#edc28a","#7ae3c8"]
    for i,crop in enumerate(crops):
        x=i*480+240
        pen.text((x,85),labels[i],font=font(23,True),fill=inks[i],anchor="mm")
        if i:pen.line((x-240,73,x-240,626),fill="#2c4556")
        tile=crop.resize((432,472),Image.Resampling.NEAREST)
        frame.paste(tile,(x-216,111),tile)
        text="Средняя ошибка RGB в центре" if not i else f"{score[i-1]:.2f}".replace(".",",")
        pen.text((x,614),text,font=font(20,bool(i)),fill=inks[i],anchor="mm")
    return frame


def record(src,folder):
    info=json.loads((src/"standing.json").read_bytes())["finish"]["stance"]
    previous=output_folder(info["version"],src.name)
    if not verified(src) or not verified(previous) or sha(previous/"walk.glb")!=info["source"]:
        raise ValueError("Unexpected stance reference")
    lib=native(ROOT)
    seq=PixelCentre(discover(ASSETS)[src.name])
    sources=[previous,src]
    before,after=[playback(u/"walk.glb") for u in sources]
    stats=np.stack([read(u) for u in sources],axis=2)
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/"stance.mp4"
    tmp=folder/"stance.build.mp4"
    fields=[file,folder/"stance.png",folder/"stance.csv",folder/"stance.json"]
    if any(p.exists() for p in fields):raise FileExistsError(folder)
    args=["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s",f"{WIDTH}x{HEIGHT}",
          "-r","15","-i","-","-an","-filter_threads","1","-vf","fps=30","-c:v","libx264",
          "-threads","2","-preset","veryfast","-g","90","-keyint_min","90","-sc_threshold","0",
          "-crf","14","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    rows=[]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as stream:
        for d in VIEWS:
            left=pairs(lib,seq,before,30,d)
            right=pairs(lib,seq,after,30,d)
            for p,((original,a),(_,b)) in enumerate(zip(left,right,strict=True)):
                if not np.allclose([metrics(original,a),metrics(original,b)],stats[d,p],rtol=0.,atol=1.e-7):
                    raise ValueError(f"Different frame at {d} / {p}")
                images=[aligned(seq.orbit,d,f) for f in (original,a,b)]
                score,count=errors(images)
                rows.append([f"D{d:02}",p+1,count,*score])
                image=panel(images,d,p,score)
                if d==24 and p==5:sample=image
                stream.stdin.write(image.tobytes())
        stream.stdin.close()
        if stream.wait():raise ValueError("Cannot write the full sequence")
    frames=int(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=nb_read_frames","-of","csv=p=0",str(tmp)],text=True))
    if frames!=720 or len(rows)!=360:raise ValueError("Lost frames")
    tmp.replace(file)
    sample.save(fields[1])
    with fields[2].open("x",encoding="utf-8-sig",newline="") as out:
        writer=csv.writer(out,delimiter=";")
        writer.writerow(["Ракурс","Фаза","Общих пикселей","Ошибка RGB до","Ошибка RGB после"])
        writer.writerows(rows)
    err=np.asarray([r[3:] for r in rows]).reshape(len(VIEWS),seq.period,2)
    data=dict(views=VIEWS,period=seq.period,frames=frames,centre=FOCUS,crop=[74,90],
              sources=[sha(path/"walk.glb") for path in sources],values=err.mean(1).tolist(),
              means=err.mean((0,1)).tolist(),improved=int((err[:,:,0]>err[:,:,1]).sum()),
              files={p.name:sha(p) for p in fields[:-1]})
    save(fields[-1],data)
    print("rear views",data["values"],"mean",data["means"],"improved",data["improved"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("version")
    parser.add_argument("output")
    args=parser.parse_args()
    throttle(1)
    name="chariot_archer"
    record(output_folder(args.version,name),output_folder(args.output,name))