"""Review the two standalone exports at the same time and camera as the complete cart."""
import argparse
import json
import subprocess

import numpy as np
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree

from night_hull import native,render
from night_review import font
from night_worker import save,sha,throttle
from refine_cabin_review import projection
from refine_cart_gallery import UNITS
from refine_cart_overview import VIEWS
from refine_cart_palette_review import BG,WHITE,MUTED,GREEN
from refine_cart_publish import pixels
from refine_highlights import encoder_environment
from refine_source import ASSETS,ROOT,discover,output_folder,PixelCentre
from rig_gltf import read_glb,TO_GLTF,accessor


def load(path):
    return json.loads(path.read_bytes())


def checked(folder):
    split=load(folder/"split.json")
    proof=load(folder/"split.motion.json")
    info=load(folder/"colour.json")
    files=["split.json","split.motion.json"]
    if (proof["checked"]!=91 or proof["phases"]!=45 or
            not 0.<=max(proof["separation_error_px"],proof["source_error_px"])<.008
            or split["source"]!=sha(folder/"assembly.glb") or split["source"]!=info["files"]["assembly.glb"]
            or info["geometry"]!=split["geometry"] or split["changed"]<1000):
        raise ValueError("Check detached animation")
    for key in ("driver","cart"):
        part=split["objects"][key]
        path=folder/(key+".glb")
        validation=folder/(key+".validation.json")
        issues=load(validation)["issues"]
        if (part["sha256"]!=sha(path) or part["joints"]!=info["joints"]
                or issues["numWarnings"] or issues["numErrors"]):
            raise ValueError("Check standalone GLB")
        files.extend([path.name,validation.name])
    return dict(assembly=split["source"],files={f:sha(folder/f) for f in files})


def surface(path,tree,expected):
    scene,raw=read_glb(path)
    verts=[]
    faces=[]
    uv=[]
    label=[]
    offset=0
    for m in scene["meshes"]:
        p,=m["primitives"]
        attr=p["attributes"]
        distance,index=tree.query(accessor(scene,raw,attr["POSITION"])@TO_GLTF)
        if distance.max()>.00001:raise ValueError("Detached geometry")
        verts.append(index)
        tri=accessor(scene,raw,p["indices"]).reshape(-1,3)
        faces.append(tri.astype(np.int32)+offset)
        offset+=len(index)
        uv.append(accessor(scene,raw,attr["TEXCOORD_0"]))
        label.extend([m["name"]]*len(tri))
    indices=np.concatenate(verts)
    if not np.array_equal(np.unique(indices),np.flatnonzero(expected)):
        raise ValueError("Detached surface mismatch")
    return indices,np.vstack(faces),np.vstack(uv),pixels(scene,raw),np.asarray(label)


def model(folder,unit):
    split=checked(folder)
    info=load(folder/"colour.json")
    src=output_folder(info["rig"],unit.name)
    if sha(src/"walk.glb")!=info["geometry"]:raise ValueError("Check phases")
    with np.load(src/"standing.npz") as parts,np.load(src/"correction.npz") as data:
        inside=parts["inside"]
        tree=cKDTree(data["base"]*float(data["scale"]))
        positions=data["points"]
    # Blender has already checked each seam copy against these poses at all keys.
    pieces=[surface(folder/(key+".glb"),tree,selected) for key,selected in (
        ("assembly",np.ones_like(inside)),("cart",~inside),("driver",inside))]
    return PixelCentre(unit),positions,pieces,split


def fit(points):
    lo=points[:,:,:2].min((0,1))
    hi=points[:,:,:2].max((0,1))
    return (lo+hi)*.5, (hi-lo)+8.


def view(lib,data,d):
    seq,positions,models,_=data
    o=seq.orbit
    q=positions@o.basis(d,30).T
    q[:,:,:2]+=o.anchor
    original=[seq.frame(d,p) for p in range(seq.period)]
    bounds=np.array([im.getbbox() for im in original])
    lo=np.floor(np.minimum(bounds[:,:2].min(0),q[:,:,:2].min((0,1)))-3.).astype(int)
    hi=np.ceil(np.maximum(bounds[:,2:].max(0),q[:,:,:2].max((0,1)))+4.).astype(int)
    width,height=hi-lo
    ratio=min(415./width,277./height)
    box=tuple(np.r_[lo,hi])
    size=tuple(np.rint([width*ratio,height*ratio]).astype(int))
    def picture(model,coords,faces,w,h):
        ids,_,uv,tex,_=model
        pixels=render(lib,coords[ids],faces,uv,tex,max(w,h))
        return Image.fromarray(pixels).crop((0,0,w,h))
    def closeup(model,mask,basis,limit):
        ids,f,_,_,names=model
        tri=np.ascontiguousarray(f[mask])
        coords=positions@basis.T
        center,dimensions=fit(coords[:,ids[np.unique(tri)]])
        zoom=min(limit/dimensions[0],268./dimensions[1])
        dims=tuple(np.rint(dimensions*zoom).astype(int))
        coords[:,:,:2]=((coords[:,:,:2]-center)*zoom+np.asarray(dims)*.5)*2.-.5
        return lambda p:picture(model,coords[p],tri,2*dims[0],2*dims[1]).resize(dims,Image.Resampling.LANCZOS)
    full,cart,driver=models
    person=closeup(driver,driver[4]=="Driver",projection(d*11.25,8.),264.)
    pieces=["Wooden frame","Wooden floor","Painted box","Supports","Front stays","Handrail","Trim"]
    empty=closeup(cart,np.isin(cart[4],pieces),projection(272+.32*((d*11.25+180)%360-180),51.),286.)
    q[:,:,:2]=(q[:,:,:2]-lo+.5)*2.-.5
    def images(p):
        row=[original[p].crop(box)]
        row.extend(picture(m,q[p],m[1],width*2,height*2) for m in (full,cart))
        return [v.resize(size,Image.Resampling.LANCZOS) for v in row]+[person(p),empty(p)]
    return images


def film(edition):
    base=output_folder(edition,"chariot").parent
    target=base/"separate.mp4"
    if target.exists():raise FileExistsError(target)
    units=discover(ASSETS)
    data={name:model(base/name,units[name]) for name in UNITS}
    lib=native(ROOT)
    pending=base/"separate.build.mp4"
    centers=(224,648,1072,1427,1731)
    labels=("Оригинал","В сборе","Без возницы","Возница","Пустой кузов")
    sheet=Image.new("RGB",(1920,1080),BG)
    pen=ImageDraw.Draw(sheet)
    pen.text((24,16),"Возница и колесница отдельно",font=font(31,True),fill=WHITE)
    pen.line((23,66,1897,66),fill="#3b5568",width=2)
    for i,(x,name) in enumerate(zip(centers,labels)):
        pen.text((x,95),name,font=font(24,True),fill=WHITE if i<2 else GREEN,anchor="mm")
    for x in (436,860,1284,1570):pen.line((x,79,x,1045),fill="#2c4458")
    for y in (424,735):pen.line((20,y,1900,y),fill="#36526b")
    lined=all("lining" in load(base/name/"split.json") for name in UNITS)
    note=("На пустой колеснице восстановлены настил и внутренняя окраска кузова." if lined else
          "Восстановленный рисунок досок под ступнями виден на пустой колеснице.")
    pen.text((24,1061),"В первых трёх столбцах общий масштаб. Справа возница и кузов показаны крупнее. "+note,
             fill=MUTED,font=font(17),anchor="lm")
    cmd=["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080",
         "-r","15","-i","-","-an","-filter_threads","1","-vf","fps=30","-c:v","h264_nvenc",
         "-g","90","-forced-idr","1","-force_key_frames","expr:gte(t,n_forced*3)","-preset","p4","-tune","hq",
         "-rc","vbr","-cq","14","-b:v","0","-pix_fmt","yuv420p","-movflags","+faststart",str(pending)]
    files={}
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,env=encoder_environment()) as stream:
        for d in VIEWS:
            rows=[view(lib,entry,d) for entry in data.values()]
            for p in range(45):
                pic=sheet.copy()
                pen=ImageDraw.Draw(pic)
                pen.text((1890,36),f"Ракурс D{d:02}    /    Фаза {p+1:02} из 45",font=font(23),fill=MUTED,anchor="rm")
                for i,images in enumerate(rows):
                    for x,im in zip(centers,images(p),strict=True):
                        pic.paste(im,(x-im.width//2,269+311*i-im.height//2),im)
                if p==5 and d in (0,24):
                    path=base/f"separate{d:02}.png"
                    pic.save(path)
                    files[path.name]=sha(path)
                stream.stdin.write(pic.tobytes())
            print("Detached view",d,flush=True)
        stream.stdin.close()
        if stream.wait():raise ValueError("Split video encoding")
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=width,height,duration,nb_read_frames,avg_frame_rate","-of","json",str(pending)]))["streams"][0]
    if (int(info["nb_read_frames"])!=720 or float(info["duration"])!=24. or info["width"]!=1920
            or info["height"]!=1080 or info["avg_frame_rate"]!="30/1"):raise ValueError(info)
    pending.replace(target)
    files[target.name]=sha(target)
    save(base/"separate.json",dict(files=files,views=VIEWS,period=45,stream=info,
                                  checks={name:value[-1] for name,value in data.items()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("edition")
    args=parser.parse_args()
    throttle(2)
    film(args.edition)