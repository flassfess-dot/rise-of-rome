"""Direct comparison of three independently registered assemblies before and after the atlas pass."""
import argparse
import csv
import json
import subprocess

import numpy as np
from PIL import Image,ImageDraw

from night_hull import render,native
from night_review import font,playback
from night_worker import save,sha,throttle
from refine_cart_gallery import UNITS
from refine_cart_publish import stage,pixels,signature
from refine_highlights import encoder_environment
from refine_source import ROOT,discover,ASSETS,PixelCentre,output_folder
from rig_gltf import read_glb

BG="#0e1824"
WHITE="#edf5fd"
MUTED="#afc7dc"
GREEN="#77e6c6"
AMBER="#f8c88a"
ORDER=(0,16,24,8,4,20,12,28,30)


def painted(folder,name):
    info=json.loads((folder/"colour.json").read_bytes())
    original,src,checks=stage(info["previous"],name)
    if (info["name"]!=name or info["source"]!=checks["parts"]["output"]
            or info["geometry"]!=checks["parts"]["source"] or info["rig"]!=checks["source"]
            or set(info["files"])!={"assembly.glb","validation.json","colour.csv"}
            or any(sha(folder/f)!=h for f,h in info["files"].items())):
        raise ValueError("Check colour export and source files")
    tree,buf=read_glb(folder/"assembly.glb")
    if signature(tree,buf)!=signature(*read_glb(original/"assembly.glb")):
        raise ValueError("Unexpected change to the rig")
    rows=list(csv.reader((folder/"colour.csv").read_text("utf-8-sig").splitlines(),delimiter=";"))[1:]
    if [(r[0],int(r[1])) for r in rows]!=[(f"D{d:02}",p+1) for d in range(32) for p in range(45)]:
        raise ValueError("Incorrect frame order")
    scores=np.asarray([r[3:5] for r in rows],float).reshape(32,45,2)
    if not np.allclose(scores.mean((0,1)),[info["scores"][j] for j in ("before","after")]):
        raise ValueError("Check frame metrics")
    return src,scores,info,pixels(tree,buf)


def previous(edition,name):
    """The earlier version can itself have a separate, verified colour atlas."""
    from refine_cart_angles import read
    folder=output_folder(edition,name)
    if (folder/"colour.json").is_file():
        source,colour,proof,tex=painted(folder,name)
        scores=read(source)
        scores[:,:,2]=colour[:,:,1]
        return source,scores,proof["files"]["assembly.glb"],tex
    _,source,proof=stage(edition,name)
    return source,read(source),proof["parts"]["output"],None


def load_item(folder,unit,compare=None):
    src,scores,info,atlas=painted(folder,unit.name)
    track=playback(src/"walk.glb")
    baseline=track
    info["comparison"]=info["source"]
    if compare:
        earlier,before,old,tex=previous(compare,unit.name)
        baseline=playback(earlier/"walk.glb")
        if tex is not None:baseline=(*baseline[:3],tex,baseline[4])
        info["comparison"]=old
        if len(track[0])!=len(baseline[0]) or len(baseline[0])!=45:
            raise ValueError("Different clip lengths")
        scores[:,:,0]=before[:,:,2]
    return PixelCentre(unit),track,atlas,scores,info,baseline


def field(lib,name,item,d):
    seq,track,new,scores,info,baseline=item
    o=seq.orbit
    focus=(0.,46.,90.) if name=="chariot_archer" else (0.,59.,89.)
    basis=o.basis(d,30)
    mid=np.rint(basis[:2]@focus+o.anchor).astype(int)
    tl=mid-[124,73]
    area=tuple(np.r_[tl,tl+[248,146]].tolist())
    def images(p):
        # Use the same registered crop for different shapes as well as different atlases.
        visible=[seq.frame(d,p)]
        for (xyz,faces,uv,_,_),atlas in [(baseline,baseline[3]),(track,new)]:
            q=xyz[p]/o.meters_per_pixel@basis.T
            q[:,:2]+=o.anchor
            visible.append(Image.fromarray(render(lib,q,faces,uv,atlas,o.canvas_size)))
        return [v.crop(area).resize((496,292),Image.Resampling.NEAREST) for v in visible]
    return images


def compose(data,d,compare=None):
    canvas=Image.new("RGB",(1920,1080),BG)
    pen=ImageDraw.Draw(canvas)
    title="Деревянная рама и крашеный кузов"
    pen.text((28,14),title,font=font(31,True),fill=WHITE)
    pen.line((28,60,1892,60),fill="#375168",width=2)
    for i,(tag,ink) in enumerate([("Оригинал",WHITE),("До правки",AMBER),("После правки",GREEN)]):
        pen.text((577+531*i,91),tag,fill=ink,font=font(26,True),anchor="mm")
        pen.line((310+531*i,77,310+531*i,1042),fill="#294252")
    for j,key in enumerate(UNITS):
        top=112+j*312
        if j:pen.line((28,top-5,1892,top-5),fill="#375168")
        tag=["С лучником","Обычная","Серпоносная"][j]
        pen.text((30,top+69),tag,fill=WHITE,font=font(29,True))
        pen.text((31,top+133),"Ошибка RGB",fill=MUTED,font=font(22))
        pen.text((31,top+161),"за 45 фаз",fill=MUTED,font=font(20))
        x,y=data[key][3][d].mean(0)
        pen.text((30,top+201),f"{x:.2f}".replace(".",","),font=font(27,True),fill=AMBER)
        pen.text((117,top+201),"→",font=font(27),fill=MUTED)
        pen.text((164,top+201),f"{y:.2f}".replace(".",","),font=font(27,True),fill=GREEN)
    pen.text((30,1054),"Ошибка измерена на всей модели до увеличения и сжатия. Чем меньше, тем ближе цвет к оригиналу.",
             font=font(17),fill=MUTED)
    return canvas


def film(edition,all_views=False,compare=None):
    base=output_folder(edition,"chariot").parent
    target=base/"materials.mp4"
    tmp=base/"materials.build.mp4"
    if target.exists():raise FileExistsError(target)
    units=discover(ASSETS)
    data={name:load_item(base/name,units[name],compare) for name in UNITS}
    lib=native(ROOT)
    directions=list(range(32)) if all_views else ORDER
    cmd=["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080",
         "-r","15","-i","-","-an","-filter_threads","1","-vf","fps=30","-c:v","h264_nvenc",
         "-g","90","-forced-idr","1","-force_key_frames","expr:gte(t,n_forced*3)","-preset","p4","-tune","hq",
         "-rc","vbr","-cq","14","-b:v","0","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    files={}
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,env=encoder_environment()) as stream:
        for i,d in enumerate(directions):
            plate=compose(data,d,compare)
            closures=[field(lib,key,data[key],d) for key in UNITS]
            for p in range(45):
                pic=plate.copy()
                pen=ImageDraw.Draw(pic)
                pen.text((1891,20),f"D{d:02}    /    Фаза {p+1:02} из 45",font=font(23),fill=MUTED,anchor="ra")
                for j,fetch in enumerate(closures):
                    for k,image in enumerate(fetch(p)):
                        pic.paste(image,(329+531*k,116+312*j),image)
                if p==5:
                    path=base/f"D{d:02}.png"
                    pic.save(path)
                    files[path.name]=sha(path)
                stream.stdin.write(pic.tobytes())
            print("Material review",d,flush=True)
        stream.stdin.close()
        if stream.wait():raise ValueError("Video encoding")
    count=int(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=nb_read_frames","-of","csv=p=0",str(tmp)],text=True))
    if count!=90*len(directions):raise ValueError("Lost comparison frames")
    tmp.replace(target)
    files[target.name]=sha(target)
    save(base/"materials.json",dict(files=files,frames=count,views=directions,period=45,
         compare=compare,sources={name:[a[4]["comparison"],a[4]["files"]["assembly.glb"]] for name,a in data.items()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("edition")
    parser.add_argument("--all",action="store_true")
    parser.add_argument("--compare",help="Earlier checked assembly for driver and material changes together")
    args=parser.parse_args()
    throttle(2)
    film(args.edition,args.all,args.compare)