"""Show both colour-corrected GLBs in the source camera, with a second view of the joints."""
import argparse
import csv
import json
import subprocess

import numpy as np
from PIL import Image,ImageDraw

from night_hull import native
from night_review import font,pairs,similarity
from night_worker import save,sha,throttle
from refine_cart_angles import read
from refine_cart_palette_review import load_item,WHITE,MUTED,GREEN,AMBER,BG
from refine_highlights import encoder_environment
from refine_source import ROOT,discover,ASSETS,output_folder


def load(version,unit):
    folder=output_folder(version,unit.name)
    seq,track,atlas,colour,info,_=load_item(folder,unit)
    scores=read(output_folder(info["rig"],unit.name))
    scores[:,:,2]=colour[:,:,1]
    return seq,(*track[:3],atlas,track[4]),scores,info["files"]["assembly.glb"]


def measure(frames):
    a,b,c=frames
    original=np.asarray(a.getchannel("A"))>127
    old=np.asarray(b.getchannel("A"))>127
    new=np.asarray(c.getchannel("A"))>127
    masks=[original&new&~old,original&old&~new,old&~original&~new,new&~original&~old]
    return [int(np.count_nonzero(m)) for m in masks]


def crop(frames):
    bounds=np.array([im.getbbox() for triplet in frames for im in triplet])
    low=bounds[:,:2].min(0)-4
    high=bounds[:,2:].max(0)+4
    w,h=high-low
    k=min(605/w,374/h)
    return tuple(np.r_[low,high].tolist()),(round(k*w),round(k*h))


def fixed(name,d,seq,shape,posts=False):
    out=Image.new("RGB",(1920,1080),BG)
    title={"chariot_archer":"Колесница с лучником","chariot":"Обычная колесница","scythed_chariot":"Серпоносная колесница"}[name]
    pen=ImageDraw.Draw(out)
    pen.text((34,18),title,font=font(35,True),fill=WHITE)
    pen.line((30,77,1890,77),fill="#39536b",width=2)
    for i,(label,col) in enumerate([("Оригинал",WHITE),("До правки",AMBER),("После правки",GREEN)]):
        pen.text((320+640*i,111),label,font=font(28,True),fill=col,anchor="mm")
        if i:pen.line((640*i,90,640*i,949),fill="#294252")
    pen.line((30,523,1890,523),fill="#39536b")
    label="Боковые стойки, накладки и рама" if posts else "Сцепка, рама и передняя стенка кузова"
    pen.text((34,537),label,font=font(22,True),fill=MUTED)
    pen.text((1884,538),"Увеличение 3×",font=font(21),fill=MUTED,anchor="ra")
    pen.line((30,960,1890,960),fill="#39536b")
    pen.text((35,981),"Совпадение силуэта     /     Ошибка цвета RGB",font=font(24,True),fill=WHITE)
    pen.text((35,1023),"Оба показателя рассчитаны по модели целиком. Чем меньше ошибка RGB, тем ближе цвет на общих пикселях.",
             font=font(19),fill=MUTED)
    o=seq.orbit
    focus=[0.,10.,91.] if name=="chariot_archer" else [0.,33.,87.]
    if posts:focus=[0.,46.,98.]
    mid=np.rint(o.basis(d,30)[:2]@focus+o.anchor).astype(int)
    return out,tuple(np.r_[mid-[101,63],mid+[101,63]].tolist()),shape


def frame(plate,d,p,images,scores):
    background,detail,(box,dims)=plate
    out=background.copy()
    pen=ImageDraw.Draw(out)
    pen.text((1885,26),f"Ракурс D{d:02}    /    Фаза {p+1:02} из 45",font=font(27),fill=MUTED,anchor="ra")
    for j,image in enumerate(images):
        x=320+640*j
        top=image.crop(box).resize(dims,Image.Resampling.NEAREST)
        zoom=image.crop(detail).resize((606,378),Image.Resampling.NEAREST)
        out.paste(top,(x-top.width//2,329-top.height//2),top)
        out.paste(zoom,(x-303,574),zoom)
        if j:
            overlap,error=scores[j-1]
            text=f"{overlap*100:.2f} %     /     {error:.2f}".replace(".",",")
            pen.text((x,994),text,font=font(29,True),fill=AMBER if j==1 else GREEN,anchor="mm")
    pen.line((34,1062,1886,1062),fill="#344958",width=5)
    pen.line((34,1062,34+round(1852*(p+1)/45),1062),fill=GREEN,width=5)
    return out


def render(previous,edition,name):
    base=output_folder(edition,name)
    path=base/"joinery.mp4"
    pending=path.with_suffix(".build.mp4")
    if path.exists():raise FileExistsError(path)
    rig=json.loads((base/"colour.json").read_bytes())["rig"]
    posts="posts" in json.loads((output_folder(rig,name)/"standing.json").read_bytes())
    unit=discover(ASSETS)[name]
    seq,before,first,digest=load(previous,unit)
    seq2,after,last,current=load(edition,unit)
    if seq.manifest()!=seq2.manifest() or seq.period!=45:raise ValueError("Check registration")
    lib=native(ROOT)
    cmd=["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080",
         "-r","15","-i","-","-an","-filter_threads","1","-vf","fps=30","-c:v","h264_nvenc",
         "-g","90","-forced-idr","1","-force_key_frames","expr:gte(t,n_forced*3)","-preset","p4","-tune","hq",
         "-rc","vbr","-cq","14","-b:v","0","-pix_fmt","yuv420p","-movflags","+faststart",str(pending)]
    files={}
    records=[]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,env=encoder_environment()) as stream:
        for d in range(32):
            a=pairs(lib,seq,before,30,d)
            b=pairs(lib,seq,after,30,d)
            images=[(ref,left,right) for (ref,left),(_,right) in zip(a,b,strict=True)]
            if len(images)!=45:raise ValueError("Incomplete walk")
            plate=fixed(name,d,seq,crop(images),posts)
            for p,pics in enumerate(images):
                scores=np.array([similarity(pics[0],x) for x in pics[1:]])
                if not np.allclose(scores,np.array([first[d,p],last[d,p]])[:,[0,2]],rtol=0.,atol=1.e-7):
                    raise ValueError(f"Different painted assembly at {d} / {p}")
                changes=measure(pics)
                records.append([f"D{d:02}",p+1,*scores.ravel().tolist(),*changes])
                pic=frame(plate,d,p,pics,scores)
                if p==int(first[d,:,0].argmin()):
                    still=base/f"sample{d:02}.png"
                    pic.save(still)
                    files[still.name]=sha(still)
                stream.stdin.write(pic.tobytes())
            print("review",d,flush=True)
        stream.stdin.close()
        if stream.wait():raise ValueError("Encoding failed")
    probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-count_frames",
        "-show_entries","stream=width,height,duration,nb_read_frames,avg_frame_rate","-of","json",str(pending)]))["streams"][0]
    if (int(probe["nb_read_frames"])!=2880 or float(probe["duration"])!=96. or probe["width"]!=1920
            or probe["height"]!=1080 or probe["avg_frame_rate"]!="30/1"):raise ValueError(probe)
    pending.replace(path)
    table=base/"joinery.csv"
    with table.open("x",encoding="utf-8-sig",newline="") as s:
        writer=csv.writer(s,delimiter=";")
        writer.writerow(["Ракурс","Фаза","IoU до","RGB MAE до","IoU после","RGB MAE после",
                         "Вернули","Потеряли","Убрали лишних","Добавили лишних"])
        writer.writerows(records)
    change=last-first
    stats=dict(mean=[float(r[:,:,0].mean()) for r in (first,last)],
               minimum=[float(r[:,:,0].min()) for r in (first,last)],
               colour=[float(r[:,:,2].mean()) for r in (first,last)],
               better=int((change[:,:,0]>0.).sum()),worse=int((change[:,:,0]<0.).sum()),
               better_views=int((change[:,:,0].mean(1)>0).sum()),
               better_rgb=int((change[:,:,2]<0.).sum()),better_rgb_views=int((change[:,:,2].mean(1)<0).sum()),
               largest_drop=float(change[:,:,0].min()),largest_colour_loss=float(change[:,:,2].max()),
               totals=np.array([r[-4:] for r in records]).sum(0).tolist())
    for item in (path,table):files[item.name]=sha(item)
    save(base/"joinery.json",dict(files=files,inputs=[digest,current],stats=stats,stream=probe,posts=posts))
    print(path,stats,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("previous")
    parser.add_argument("edition")
    parser.add_argument("name")
    args=parser.parse_args()
    throttle(2)
    render(args.previous,args.edition,args.name)