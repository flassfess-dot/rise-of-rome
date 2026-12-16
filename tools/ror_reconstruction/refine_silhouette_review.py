"""Directly replay source and fitted GLBs, checking every displayed key against the score table."""
import argparse
import json
import subprocess

import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as ndi

from night_hull import native
from night_review import font,playback,pairs
from night_worker import save,sha,throttle
from refine_asset_diagnose import entries,load_export
from refine_asset_gallery import NAMES
from refine_export import metrics
from refine_highlights import encoder_environment
from refine_source import ROOT,ASSETS,output_folder,discover

VIEWS=(0,16,24,8,4,20,12,28)
BG="#10161f"
CARD="#222f3e"
BORDER="#354556"
MUTED="#afc1d4"
TXT="#eff5ff"
PLUS="#3de2bf"
MINUS="#fc799d"
REMAIN="#f6b757"
W,H=456,464
COLUMNS=tuple(24+472*j for j in range(4))


def read(path):
    return json.loads(path.read_bytes())


def percent(v):
    return f"{v*100:.2f}".replace(".",",")+" %"


def classify(src,before,after):
    a,b,c=(np.asarray(im)[:,:,3]>127 for im in (src,before,after))
    out=np.zeros(a.shape,np.uint8)
    out[a&b&c]=1
    out[(a!=b)&(a==c)]=2
    out[(a==b)&(a!=c)]=3
    out[(a!=b)&(a!=c)]=4
    return out


def bounds(tags):
    # Same framing throughout this view. The camera never tracks a foot.
    y,x=np.where(tags.max(0)>0)
    x0,x1,y0,y1=x.min(),x.max()+1,y.min(),y.max()+1
    zoom=min((W-24)/(x1-x0),(H-28)/(y1-y0))
    box=(int(x0),int(y0),int(x1),int(y1))
    # Pick a fixed detail with evidence of a change throughout this cycle.
    focus=np.sum((tags==2)|(tags==3),axis=0,dtype=float)
    if not focus.any():focus=np.sum(tags==4,axis=0,dtype=float)
    if not focus.any():focus=tags.max(0).astype(float)
    factor=max(4,min(9,round(zoom*2.7)))
    w,h=W//factor,304//factor
    heat=ndi.uniform_filter(focus,(h,w),mode="constant")
    v,u=np.unravel_index(heat.argmax(),heat.shape)
    x,y=int(u-w//2),int(v-h//2)
    return box,zoom,(x,y,x+w,y+h),factor


def layout(name,d,seq,j,n,avg,factor):
    sheet=Image.new("RGB",(1920,1080),BG)
    pen=ImageDraw.Draw(sheet)
    pen.text((25,19),NAMES[name],font=font(36,True),fill=TXT)
    pen.text((26,69),f"Ракурс D{d:02}   /   {j+1} из {n}       •       Полный цикл, 15 фаз в секунду",font=font(21),fill=MUTED)
    pen.text((1888,27),f"Средний IoU по 32 ракурсам     {percent(avg[0])}    →    {percent(avg[1])}",
             font=font(24,True),fill=PLUS,anchor="ra")
    pen.line((24,108,1896,108),fill=BORDER,width=2)
    for i,(x,title) in enumerate(zip(COLUMNS,("Спрайт игры","До правки","После правки","Изменения силуэта"))):
        pen.text((x+1,128),title,font=font(24,True),fill=PLUS if i==2 else TXT)
        for y,h in ((172,H),(701,304)):
            pen.rounded_rectangle((x,y,x+W-1,y+h-1),radius=10,fill=CARD,outline=BORDER,width=1)
    pen.text((24,656),f"Фрагмент в масштабе ×{factor}   /   одно окно на весь цикл",font=font(22),fill=MUTED)
    for x,label,col in ((24,"Исправлено",PLUS),(283,"Новая ошибка",MINUS),(568,"Осталось исправить",REMAIN)):
        pen.rounded_rectangle((x,1036,x+20,1056),4,fill=col)
        pen.text((x+32,1034),label,font=font(21),fill=TXT)
    pen.text((1894,1034),"IoU измеряет совпадение силуэтов. Цвет оценивается отдельно.",font=font(21),fill=MUTED,anchor="ra")
    return sheet


def compose(template,images,tag,p,period,scores,window):
    box,zoom,detail,factor=window
    page=template.copy()
    pen=ImageDraw.Draw(page)
    pen.text((1888,69),f"Фаза {p+1:02} из {period}",font=font(21),fill=MUTED,anchor="ra")
    pen.line((24,108,24+1872*(p+1)/period,108),fill=PLUS,width=2)
    for j in range(2):
        pen.text((COLUMNS[j+1]+W-1,130),percent(scores[j,0]),font=font(23,True),fill=TXT,anchor="ra")
    palette=np.array([[0,0,0,0],[95,115,137,255],[61,226,191,255],[252,121,157,255],[246,183,87,255]],np.uint8)
    mask=Image.fromarray(palette[tag])
    for i,(x,im) in enumerate(zip(COLUMNS,(*images,mask))):
        tile=im.crop(box)
        size=tuple(round(k*zoom) for k in tile.size)
        tile=tile.resize(size,Image.Resampling.NEAREST if i==3 else Image.Resampling.BICUBIC)
        tx,ty=x+(W-tile.width)//2,172+(H-tile.height)//2
        page.paste(tile,(tx,ty),tile)
        if i==3:
            frame=[round(tx+(detail[k]-box[0])*zoom) if k%2==0 else
                   round(ty+(detail[k]-box[1])*zoom) for k in range(4)]
            frame[0],frame[1]=max(frame[0],x+3),max(frame[1],175)
            frame[2],frame[3]=min(frame[2],x+W-4),min(frame[3],172+H-4)
            pen.rectangle(frame,outline=TXT,width=1)
        tile=im.crop(detail)
        tile=tile.resize(tuple(k*factor for k in tile.size),Image.Resampling.NEAREST)
        page.paste(tile,(x+(W-tile.width)//2,701+(304-tile.height)//2),tile)
    counts=np.bincount(tag.ravel(),minlength=5)
    pen.text((1889,656),f"Изменилось пикселей    {counts[2]+counts[3]}",font=font(21),fill=MUTED,anchor="ra")
    return page


def frames(lib,seq,tracks,d,values):
    images=[]
    for p,((src,a),(_,b)) in enumerate(zip(*(pairs(lib,seq,t,30,d) for t in tracks),strict=True)):
        if not np.allclose([metrics(src,im) for im in (a,b)],values[d,p],rtol=0.,atol=.000001):
            raise ValueError(f"Mismatch D{d:02} key {p}")
        images.append((src,a,b))
    if len(images)!=seq.period:raise ValueError("Missing frames")
    return images,np.stack([classify(*item) for item in images])


def directions(values,extended):
    worst=int(np.unravel_index(values[:,:,1,0].argmin(),values.shape[:2])[0])
    extra=()
    if extended:
        delta=values[:,:,1,0]-values[:,:,0,0]
        loss=int(np.unravel_index(delta.argmin(),delta.shape)[0])
        extra=((worst-1)%32,(worst+1)%32,loss,(loss-1)%32,(loss+1)%32,2,6,26)
    return list(dict.fromkeys((worst,*extra,*VIEWS)))


def movie(lib,row,unit,folder,dest,preview=False,extended=False,previous=None):
    name=row[0]
    record=read(folder/"result.json")
    if name!=record["name"] or any(sha(folder/f)!=h for f,h in record["files"].items()):
        raise ValueError("Stale export")
    seq,before,scores,original=load_export(row,unit)
    values=np.asarray(read(folder/"scores.json")["values"])
    seed=record.get("phase_reference")
    if seed and seed["digest"]==row[-1]:
        reference=output_folder(row[1],name)
        if (previous is not None or seed["version"]!=row[1]
                or sha(reference/"result.json")!=seed["record"]):
            raise ValueError("Phase reference mismatch")
        aligned=np.asarray(read(reference/"scores.json")["values"])
        if not np.array_equal(aligned[:,:,0],values[:,:,0]):raise ValueError("Different initial scores")
        values[:,:,0]=aligned[:,:,1]
    if previous is not None:
        chain=read(previous/"result.json")
        paired=np.asarray(read(previous/"scores.json")["values"])
        if (previous.name!=name or record["source"]!=chain["files"]["assembly.glb"]
                or chain["source"]!=row[-1] or not np.array_equal(values[:,:,0],paired[:,:,1])
                or any(sha(previous/f)!=h for f,h in chain["files"].items())):
            raise ValueError("Broken comparison chain")
        values[:,:,0]=paired[:,:,0]
    if not np.array_equal(values[:,:,0],scores):raise ValueError("Different baseline")
    after=playback(folder/"walk.glb")
    avg=values[:,:,:,0].mean((0,1))
    views=directions(values,extended)
    worst=views[0]
    dest.mkdir(parents=True,exist_ok=False)
    pending=dest/"walk.build.mp4"
    target=dest/"walk.mp4"
    files={}
    chapters=[]
    if preview:
        pictures,tags=frames(lib,seq,(before,after),worst,values)
        p=int(values[worst,:,1,0].argmin())
        rect=bounds(tags)
        sheet=layout(name,worst,seq,0,1,avg,rect[-1])
        compose(sheet,pictures[p],tags[p],p,seq.period,values[worst,p],rect).save(dest/"preview.png")
        print(name,worst,p,flush=True)
        return
    cmd=["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080",
         "-r","15","-i","-","-an","-filter_threads","1","-vf","fps=30","-c:v","h264_nvenc",
         "-g",str(2*seq.period),"-forced-idr","1","-force_key_frames",f"expr:gte(t,n_forced*{seq.period/15})",
         "-preset","p4","-tune","hq","-rc","vbr","-cq","14","-b:v","0","-pix_fmt","yuv420p",
         "-movflags","+faststart",str(pending)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,env=encoder_environment()) as stream:
        for i,d in enumerate(views):
            pictures,tags=frames(lib,seq,(before,after),d,values)
            rect=bounds(tags)
            p0=int(values[d,:,1,0].argmin())
            sheet=layout(name,d,seq,i,len(views),avg,rect[-1])
            chapters.append(dict(view=d,start=i*seq.period/15,poster_phase=p0+1,detail=rect[2]))
            for p,pic in enumerate(pictures):
                page=compose(sheet,pic,tags[p],p,seq.period,values[d,p],rect)
                if p==p0:
                    f=dest/f"D{d:02}.png"
                    page.save(f)
                    files[f.name]=sha(f)
                stream.stdin.write(page.tobytes())
        stream.stdin.close()
        if stream.wait():raise ValueError("Encoding failed")
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=width,height,duration,nb_read_frames,avg_frame_rate","-of","json",str(pending)]))["streams"][0]
    count=seq.period*len(views)*2
    if (int(info["nb_read_frames"])!=count or abs(float(info["duration"])-count/30)>.0001 or info["width"]!=1920
            or info["height"]!=1080 or info["avg_frame_rate"]!="30/1"):raise ValueError(info)
    pending.replace(target)
    files[target.name]=sha(target)
    save(dest/"review.json",dict(files=files,chapters=chapters,stream=info,reference=sha(original),
                                  source=folder.parent.name,model=sha(folder/"result.json")))
    print(name,views,info["duration"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("baseline")
    parser.add_argument("models")
    parser.add_argument("edition")
    parser.add_argument("names",nargs="+")
    parser.add_argument("--preview",action="store_true")
    parser.add_argument("--neighbors",action="store_true",help="Include the worst regression and adjacent views")
    args=parser.parse_args()
    throttle(2)
    rows={r[0]:r for r in entries(args.baseline)[1]}
    units=discover(ASSETS)
    lib=native(ROOT)
    for name in args.names:
        movie(lib,rows[name],units[name],output_folder(args.models,name),
              output_folder(args.edition,name),args.preview,args.neighbors)