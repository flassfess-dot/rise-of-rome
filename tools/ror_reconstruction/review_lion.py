"""Audit the re-imported lion against all original views and encode the comparison."""
import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image, ImageDraw

from measure_cycle import iou, native_projection
from orbit import Orbit
from reconstruct_cycle import sha256, write_json
from review_walk_audit import font
from rig_gltf import read_glb,read_mesh,accessor
from rig_weights import joint_frames


def read(path):
    return json.loads(path.read_bytes())


def deformation(v,f,poses):
    a,b,c=v[f].astype(float).transpose(1,0,2)
    d=np.stack([b-a,c-a],axis=-1)
    _,R=np.linalg.qr(d)
    R=np.linalg.inv(R)
    w=np.linalg.norm(np.cross(b-a,c-a),axis=1)
    w/=w.sum()
    sig=[]
    for p in poses:
        u,t,s=p[f].transpose(1,0,2)
        J=np.stack((t-u,s-u),-1)@R
        sig.append(np.linalg.svd(J,compute_uv=False))
    sig=np.array(sig)
    return dict(stretch_2=float(((sig[:,:,0]>2)@w).mean()),compression_half=float(((sig[:,:,1]<.5)@w).mean()),
                stretch_peak=float(sig[:,:,0].max()),min_ratio=float(sig[:,:,1].min()))


def measure(cycle,rig):
    setup=read(cycle/"cycle-input.json")["preset"]
    cam=read(rig/"rendered/render.json")
    geo=read(rig/"geometry.json")
    model=rig/"lion-rig.glb"
    digest=sha256(model)
    if not (digest==geo["glb_sha256"]==cam["model_sha256"]==read(rig/"fit.json")["model_sha256"]):
        raise ValueError("Stale model, geometry test or renders")
    if geo["samples"]<480 or geo["samples_with_crossings"] or geo["loop_error_m"]>1.e-5:
        raise ValueError("Check geometry between the keys")
    issues=read(rig/"khronos.json")["issues"]
    assert not (issues["numErrors"] or issues["numWarnings"])
    assert cam["frames"]==setup["frames_per_direction"]==30 and cam["directions"]==32
    assert cam["sampled_phases"]==list(range(30))
    size,affine=native_projection(setup,cam)
    matches=np.empty((30,32))
    clipped=0
    bounds=[]
    for p in range(30):
        for d in range(32):
            with Image.open(cycle/f"phases/{p:02}/views/{d:02}.png") as im:
                a=np.array(im.getchannel("A"))>127
            with Image.open(rig/f"rendered/{p:02}/{d:02}.png") as im:
                alpha=im.getchannel("A")
                l,t,r,b=alpha.getbbox()
                if min(l,t,im.width-r,im.height-b)<1:
                    clipped+=1
                projected=alpha.transform(size,Image.Transform.AFFINE,affine,Image.Resampling.BILINEAR)
                b=np.asarray(projected)>127
            matches[p,d]=iou(a,b)
            y,x=np.where(a|b)
            u,w=center(d)
            bounds.append([max(abs(x+.5-u)),max(abs(y+.5-w))])
    if clipped:
        raise ValueError("Recheck framing")
    file,buf=read_glb(model)
    primitive=file["meshes"][0]["primitives"][0]
    attrs=primitive["attributes"]
    ids=accessor(file,buf,attrs["JOINTS_0"])
    w=accessor(file,buf,attrs["WEIGHTS_0"]).astype(float)
    v,_,tri,_,atlas=read_mesh(model)
    rot,off=joint_frames(file,buf)
    poses=(((np.einsum("vkij,vj->vki",r[ids],v)+o[ids])*w[:,:,None]).sum(1) for r,o in zip(rot,off))
    distort=deformation(v,tri,poses)
    phase,view=map(int,np.unravel_index(matches.argmin(),matches.shape))
    floor=np.array([min(e["soles"]) for e in geo["rows"]])
    measurement=dict(glb_sha256=digest,pairs=matches.size,mean_iou=float(matches.mean()),
                     worst_iou=float(matches.min()),worst_phase=phase,worst_view=view,clipped=clipped,
                     by_view=matches.mean(0).tolist(),by_phase=matches.mean(1).tolist(),
                     max_half_bounds=np.max(bounds,0).tolist(),deformation=distort,
                     texture_px=list(atlas.shape[:2])[::-1],min_paw_range_m=[float(floor.min()),float(floor.max())])
    write_json(rig/"registered.json",measurement)
    print("Measurements",{k:v for k,v in measurement.items() if not k.startswith("by_")},flush=True)
    return setup,cam,measurement


PAPER=(242,245,243)
FIELD=(34,48,57)
INK=(23,43,51)
TEAL=(9,117,99)
MUTED=(63,90,95)
GOLD=(255,196,97)
MINT=(96,246,218)
FPS=30
SIZE=(1536,864)
TILE=(730,626)
X=(28,778)


def center(view):
    # The midpoint of the nose-to-tail span is behind the anchor.
    # Rotate this pivot with the camera. Never centre a frame on its mask.
    yaw=(view-8)*math.pi/16
    return 180.5+25*math.sin(yaw),167.0-12.5*math.cos(yaw)


def panel(path,dim,scale,focus,affine=None):
    a=1/scale
    x,y=focus[0]-dim[0]*a/2,focus[1]-dim[1]*a/2
    if affine is not None:
        mul,_,dx,_,_,dy=affine
        x,y,a=x*mul+dx,y*mul+dy,a*mul
    with Image.open(path) as im:
        pic=im.convert("RGBA").transform(dim,Image.Transform.AFFINE,(a,0,x,0,a,y),
             Image.Resampling.NEAREST if affine is None else Image.Resampling.BICUBIC)
        base=Image.new("RGB",dim,FIELD)
        base.paste(pic,mask=pic.getchannel("A"))
        return base


def skeleton(pic,orbit,cam,phase,view,scale,focus):
    result=Image.blend(pic,Image.new("RGB",pic.size,(15,28,37)),.35)
    lines=Image.new("RGBA",(pic.width*2,pic.height*2))
    draw=ImageDraw.Draw(lines)
    seg=np.asarray(cam["bone_segments_m"][phase])
    xy=seg@orbit.basis(view,cam["elevation"])[:2].T/orbit.meters_per_pixel+np.array(orbit.anchor)+.5
    xy=(xy-focus)*scale+np.array(pic.size)/2
    # Keep the actual bone segments. Thin links show parent offsets,
    # including the moving scapulae and the two hip joint origins.
    for child,parent in cam["links"]:
        a=tuple(2*xy[parent,0 if child in cam["branches"] else 1])
        b=tuple(2*xy[child,0])
        draw.line((a,b),fill=(156,188,198),width=3)
    for name,pair in zip(cam["bone_names"],xy*2):
        a,b=map(tuple,pair)
        color=MINT if name.endswith(".L") else GOLD if name.endswith(".R") else (249,244,220)
        draw.line((a,b),fill=(14,32,40),width=10)
        draw.line((a,b),fill=color,width=5)
        for u,v in (a,b):
            draw.ellipse((u-7,v-7,u+7,v+7),fill=color,outline=FIELD,width=2)
    lines=lines.resize(pic.size,Image.Resampling.LANCZOS)
    result.paste(lines,mask=lines.getchannel("A"))
    return result

def movie(cycle,rig,folder,cfg,cam,measured,ffmpeg):
    orbit=Orbit(**cfg)
    _,affine=native_projection(cfg,cam)
    n=cam["frames"]
    tree,_=read_glb(rig/"lion-rig.glb")
    bone_order=cam["bone_names"]
    joints=tree["skins"][0]["joints"]
    lookup={j:bone_order.index(tree["nodes"][j]["name"]) for j in joints}
    cam["links"]=[(lookup[c],lookup[j]) for j in joints for c in tree["nodes"][j].get("children",[])]
    cam["branches"]={lookup[j] for j in joints if tree["nodes"][j]["name"].split(".")[0] in
                     {"Thigh","UpperArm"} or tree["nodes"][j]["name"]=="Tail.01"}
    hx,hy=measured["max_half_bounds"]
    scale=min(2.42,350/hx,295/hy)
    small=min(1.17,169/hx,145/hy)
    natural=round(n*cam["frame_ms"]*FPS*5/1000)
    assert natural==99
    def layout(title,note):
        page=Image.new("RGB",SIZE,PAPER)
        d=ImageDraw.Draw(page)
        d.text((26,14),title,font=font(36,True),fill=INK)
        d.text((1508,24),note,font=font(23),fill=MUTED,anchor="ra")
        return page,d

    def cards(p,v,dim,mag,focus,frame=None):
        file=f"{p:02}/{v:02}.png" if frame is None else f"orbit/{frame:04}.png"
        a=panel(cycle/f"phases/{p:02}/views/{v:02}.png",dim,mag,focus)
        b=panel(rig/"rendered"/file,dim,mag,focus,affine)
        return a,b

    @lru_cache(maxsize=60)
    def fixed(p,v,kind):
        detail=kind=="detail"
        mag=3.0 if detail else scale
        focus=(180.5,169.) if detail else center(v)
        a,b=cards(p,v,TILE,mag,focus)
        if kind=="bones":
            b=skeleton(b,orbit,cam,p,v,mag,focus)
        return a,b

    def compare(p,v,note,kind="walk",frame=None):
        titles={"walk":"Лев   /   Цикл ходьбы","detail":"Лев   /   Движение лап",
                "bones":"Лев   /   Скелет в движении","orbit":"Лев   /   Обзор на 360°"}
        page,d=layout(titles[kind],note)
        if frame is None:
            images=fixed(p,v,kind)
        else:
            angle=cfg["front_index"]+32*frame/cam["orbit_frames"]
            images=cards(p,v,TILE,scale,center(angle),frame)
        d.text((X[0],79),"Оригинал  ·  игровой спрайт" if frame is None else "Оригинал  ·  ближайший ракурс",
               font=font(25,True),fill=INK)
        d.text((X[1],79),"3D-модель  ·  33 кости" if kind=="bones" else "3D-модель  ·  один скелет",
               font=font(25,True),fill=TEAL)
        for x,im in zip(X,images):
            page.paste(im,(x,125))
        d.text((28,791),f"Ракурс {v:02}    /    Фаза {p:02}",font=font(22,True),fill=INK)
        for j in range(n):
            x=376+j*25
            d.rounded_rectangle((x,803,x+20,812),radius=3,fill=TEAL if j<=p else (196,211,208))
        d.text((1508,791),"30 фаз    ·    32 ракурса",font=font(22),fill=MUTED,anchor="ra")
        return page

    def gallery(p,first):
        page,d=layout("Лев   /   Все направления",f"Ракурсы {first:02}–{first+3:02}    ·    Один полный шаг")
        for j in range(4):
            view=first+j
            x,y=28+j%2*750,80+j//2*385
            d.text((x,y),f"{view:02}    Оригинал",font=font(20,True),fill=INK)
            d.text((x+369,y),"3D-модель",font=font(20,True),fill=TEAL)
            for k,im in enumerate(cards(p,view,(361,333),small,center(view))):
                page.paste(im,(x+k*369,y+32))
        return page

    compare(9,12,"Вид в три четверти").save(folder/"lion-comparison.png")
    compare(measured["worst_phase"],measured["worst_view"],"Наибольшее расхождение силуэта").save(
            folder/"lion-worst.png")
    compare(9,0,"Вид сбоку","bones").save(folder/"lion-skeleton.png")
    cmd=[ffmpeg,"-v","error","-f","rawvideo","-pix_fmt","rgb24","-s","1536x864","-r",str(FPS),
         "-i","-","-an","-c:v","libx264","-threads","6","-crf","16","-preset","fast",
         "-pix_fmt","yuv420p","-movflags","+faststart",str(folder/"lion-comparison.mp4")]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder:
        def send(page):
            encoder.stdin.write(page.tobytes())
        for i in range(natural):
            send(compare(round(i*5*n/natural)%n,12,"Игровой темп"))
        for v in (0,16):
            for i in range(2*n):
                send(compare(i//2,v,"Крупный план    ·    Замедление в 3 раза","detail"))
        for v,name in ((8,"Спереди"),(0,"Сбоку"),(20,"Сзади в три четверти"),
                       (24,"Со спины"),(16,"С другого бока"),(10,"Спереди в три четверти")):
            print("View",v,flush=True)
            for i in range(2*n):
                send(compare(i//2,v,name+"    ·    Замедление в 3 раза"))
        for first in range(0,32,4):
            print("Gallery",first,flush=True)
            for p in range(n):
                send(gallery(p,first))
        for v in (0,12):
            for i in range(2*n):
                send(compare(i//2,v,"Замедление в 3 раза","bones"))
        for i in range(cam["orbit_frames"]):
            if i%60==0:
                print("Orbit",i,flush=True)
            p=round(i*n*cam["orbit_cycles"]/cam["orbit_frames"])%n
            v=(cfg["front_index"]+round(i*32/cam["orbit_frames"]))%32
            send(compare(p,v,"Замедление в 3 раза","orbit",i))
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Movie encoding failed")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cycle",type=Path)
    cli.add_argument("rig",type=Path)
    cli.add_argument("--ffmpeg",default="ffmpeg")
    args=cli.parse_args()
    settings=measure(args.cycle,args.rig)
    with TemporaryDirectory(dir=args.rig) as tmp:
        movie(args.cycle,args.rig,Path(tmp),*settings,args.ffmpeg)
        for file in Path(tmp).iterdir():
            file.replace(args.rig/file.name)
