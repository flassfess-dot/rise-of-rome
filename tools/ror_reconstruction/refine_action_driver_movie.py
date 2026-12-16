"""Show the moving driver's registration on the eight directions withheld from tracking."""
import argparse
import json
import subprocess
import numpy as np
from PIL import Image,ImageDraw

from night_hull import render,native
from night_review import font,playback
from night_worker import save,sha,throttle
from refine_action_review import inputs
from refine_action_driver_check import posed,residuals
from refine_cart_palette_review import BG,WHITE,MUTED,GREEN,AMBER
from refine_highlights import encoder_environment
from refine_source import ROOT,output_folder

VIEWS=range(2,32,4)


def read(path):
    return json.loads(path.read_bytes())


def load(base):
    info=read(base/"result.json")
    if any(sha(base/f)!=v for f,v in info["files"].items()):raise ValueError("Check replay")
    scores=np.asarray(read(base/"scores.json")["values"])[:,:,1]
    return playback(base/"walk.glb")[:4],scores,info["files"]["assembly.glb"]


def measure(body,guide,before,after,basis,offset,game,scale):
    driver=read(guide/"driver.json")
    check=read(guide/"motion.json")
    fixed=read(body/"registration.json")
    if (driver["body"]!=sha(body/"body.glb") or driver["samples"]!=sha(guide/"samples.npz")
            or check["source"]!=sha(guide/"driver.json")):raise ValueError("Changed registration")
    src=output_folder(read(body/"body.json")["input"],body.name)
    with np.load(src/"cameras.npz") as pack:center=pack["pivot"]
    with np.load(guide/"samples.npz") as pack:
        use=pack["d"]%4==2
        d,y,x,pts,f,w=[pack[k][use] for k in ("d","y","x","pts","ids","weights")]
    if not np.array_equal(before[1],after[1]) or not np.array_equal(before[2],after[2]):
        raise ValueError("Different topology")
    base=game[d,0,y,x,:3].astype(float)
    uv=np.column_stack([x,y])
    mat=basis[d,:2,:]
    rows=np.zeros((32,45,4))
    weights=np.bincount(d,minlength=32)
    previous=np.array(check["actions"]["walk"]["rows"])[:,:,0]
    for i in range(45):
        def surface(mesh):
            return ((mesh[0][i,f]/scale)*w[:,:,None]).sum(1)
        def move(rec,pivot):
            return posed(pts,np.asarray(rec["actions"]["walk"]["rows"][i]),pivot)
        old,new=surface(before),surface(after)
        if i==0 and np.max(abs(old-pts))>.0005:raise ValueError("Anchor points moved")
        # Use the same game pixels and the same barycentric weights in both exports.
        for j,pos in enumerate((move(fixed,center),move(driver,driver["pivot"]),old,new)):
            q=uv+(mat*(pos-pts)[:,None]).sum(2)
            err=residuals(base,game[:,i],d,q)
            rows[:,i,j]=np.bincount(d,err,minlength=32)/np.maximum(weights,1)
    all_views=np.average(rows,weights=weights,axis=0)
    if not np.allclose(previous[:,1:],all_views[:,:3],atol=.00002):
        raise ValueError("Prior measurements do not match")
    return rows,weights,all_views


def stats(old,new,samples,weights,means):
    diff=new-old
    return dict(count=int(weights.sum()),samples=weights.tolist(),phases=means.tolist(),
                labels=["frame","unrestricted","previous","updated"],
                scores=means.mean(0).tolist(),per_view=samples[list(VIEWS)].mean(1).tolist(),
                improved=int((means[:,3]<means[:,2]).sum()),
                improved_views=int((samples[:,:,3]<samples[:,:,2]).sum()),
                iou=(np.array([old,new])[:,:,:,0].mean((1,2))*100).tolist(),
                rgb=np.array([old,new])[:,:,:,2].mean((1,2)).tolist(),
                silhouettes=[int((diff[:,:,0]>0).sum()),int((diff[:,:,0]<0).sum())],
                colours=[int((diff[:,:,2]<0).sum()),int((diff[:,:,2]>0).sum())])


def number(f):
    return f"{f:.2f}".replace(".",",")


def sheet(d,data,count):
    page=Image.new("RGB",(1920,1080),BG)
    pen=ImageDraw.Draw(page)
    pen.text((30,18),"Колесница с лучником    /    Движение возницы",font=font(34,True),fill=WHITE)
    pen.text((1890,23),f"Контрольный ракурс D{d:02}     •     {list(VIEWS).index(d)+1} из 8",font=font(26),fill=MUTED,anchor="ra")
    pen.line((30,72,1890,72),fill="#374959",width=2)
    for j,(label,c) in enumerate(zip(["Спрайт игры","До поправки","С поправкой движения"],[WHITE,AMBER,GREEN])):
        x=30+j*626
        pen.text((x,85),label,font=font(27,True),fill=c)
        pen.rounded_rectangle((x,131,x+607,738),radius=10,fill="#223040")
    pen.text((30,766),"Ошибка совмещения по цвету",font=font(26,True),fill=WHITE)
    pen.text((447,768),f"{count:,} опорных точек  ·  меньше — лучше".replace(","," "),font=font(23),fill=MUTED)
    pen.text((1408,766),"Среднее за цикл",font=font(26,True),fill=WHITE)
    top=max(10,int(np.ceil(data[:,[0,2,3]].max()/10)*10))
    for k in range(3):
        y=1001-k*87
        pen.line((82,y,1358,y),fill="#35495a",width=1)
        pen.text((68,y),f"{k*top/2:g}",anchor="rm",font=font(19),fill=MUTED)
    for k in (0,10,20,30,40,44):
        pen.text((82+29*k,1025),str(k+1),font=font(20),fill=MUTED,anchor="mm")
    for j,(idx,label,c) in enumerate(((0,"Вместе с кузовом","#93acce"),(2,"До поправки",AMBER),(3,"С поправкой",GREEN))):
        line=[(82+29*p,1001-174*u/top) for p,u in enumerate(data[:,idx])]
        pen.line(line,fill=c,width=3,joint="curve")
        y=855+58*j
        pen.ellipse((1408,y-7,1422,y+7),fill=c)
        pen.text((1442,y),label,font=font(24),anchor="lm",fill=WHITE)
        pen.text((1880,y),number(data[:,idx].mean()),font=font(28,True),fill=c,anchor="rm")
    pen.text((1407,1027),"Цвет каждой точки сверяется с первой фазой.",font=font(19),fill=MUTED)
    for i,(_,_,old,new) in enumerate(data):
        x=82+29*i
        colour=GREEN if old-new>.00001 else "#ff8b89" if new-old>.00001 else "#526981"
        pen.rounded_rectangle((x-11,1044,x+11,1052),radius=2,fill=colour)
    pen.text((1407,1051),"Зелёный — ошибка ниже, красный — выше.",font=font(19),fill=MUTED)
    return page


def frame(template,p,pics):
    page=template.copy()
    pen=ImageDraw.Draw(page)
    x=82+29*p
    pen.line((x,817,x,1007),fill=WHITE,width=2)
    pen.rectangle((x-13,1042,x+13,1054),outline=WHITE,width=1)
    pen.text((1358,768),f"Фаза {p+1:02} из 45",font=font(23,True),fill=WHITE,anchor="ra")
    for i,pic in enumerate(pics):
        crop=Image.fromarray(pic).resize((606,606),Image.Resampling.LANCZOS)
        page.paste(crop,(31+626*i,132),crop)
    return page


def render_movie(folder,lib,basis,offset,game,scale,meshes,rows,weights,demo=False):
    target=folder/"driver.mp4"
    tmp=folder/"driver.build.mp4"
    def view(mesh,d,i):
        v,f,u,c=mesh
        q=(v[i]/scale)@basis[d].T
        q[:,:2]-=offset[d]+.5
        return render(lib,q,f,u,c,len(game[d,i]))
    def shot(template,d,i):
        return frame(template,i,[game[d,i],*[view(m,d,i) for m in meshes]])
    if demo:
        for d in (2,14,26):
            shot(sheet(d,rows[d],weights[d]),d,39).save(folder/f"D{d:02}.png")
        return {}
    cmd=["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080",
         "-r","15","-i","-","-an","-filter_threads","1","-vf","fps=30","-c:v","h264_nvenc",
         "-g","90","-forced-idr","1","-force_key_frames","expr:gte(t,n_forced*3)",
         "-preset","p4","-tune","hq","-rc","vbr","-cq","14","-b:v","0","-pix_fmt","yuv420p",
         "-movflags","+faststart",str(tmp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,env=encoder_environment()) as stream:
        for d in VIEWS:
            template=sheet(d,rows[d],weights[d])
            for i in range(45):
                pic=shot(template,d,i)
                if i==39:pic.save(folder/f"D{d:02}.png")
                stream.stdin.write(pic.tobytes())
        stream.stdin.close()
        if stream.wait():raise ValueError("Encode failed")
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=width,height,duration,nb_read_frames,avg_frame_rate","-of","json",str(tmp)]))["streams"][0]
    if (int(info["nb_read_frames"])!=720 or float(info["duration"])!=24 or info["width"]!=1920
            or info["height"]!=1080 or info["avg_frame_rate"]!="30/1"):raise ValueError(info)
    tmp.rename(target)
    return info


def run(action,study,previous,version,out,demo):
    name="chariot_archer"
    body=output_folder(action,name)
    guide=output_folder(study,name)
    dest=output_folder(out,name)
    a,old,first=load(output_folder(previous,name))
    b,new,second=load(output_folder(version,name))
    if read(guide/"driver.json").get("region","upper")!="upper":raise ValueError("Check body region")
    if first!=read(guide/"driver.json")["source"] or (not demo and first==second):raise ValueError("Check prior edition")
    meta,_,clips,basis,offset=inputs(body)
    game=clips["walk"]
    rows,weights,means=measure(body,guide,a,b,basis,offset,game,meta["scale"])
    summary=stats(old,new,rows,weights,means)
    print({k:v for k,v in summary.items() if k not in ("samples","phases","per_view")},flush=True)
    dest.mkdir(parents=True,exist_ok=False)
    np.savez(dest/"tracking.npz",error=rows,samples=weights)
    info=render_movie(dest,native(ROOT),basis,offset,game,meta["scale"],(a,b),rows,weights,demo)
    save(dest/"review.json",dict(before=first,after=second,motion=sha(guide/"motion.json"),summary=summary,
                                  views=list(VIEWS),stream=info,files={f.name:sha(f) for f in dest.iterdir()}))
    print(info,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("actions")
    parser.add_argument("study")
    parser.add_argument("previous")
    parser.add_argument("version")
    parser.add_argument("output")
    parser.add_argument("--preview",action="store_true")
    args=parser.parse_args()
    throttle(2)
    run(args.actions,args.study,args.previous,args.version,args.output,args.preview)