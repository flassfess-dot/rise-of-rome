"""Localize chariot silhouette errors that might be resolved by changing only the wheels."""
import argparse
import json

import numpy as np
from PIL import Image,ImageDraw,ImageFilter
from scipy.spatial import cKDTree,ConvexHull

from night_hull import native,render
from night_review import font,playback
from night_worker import save,sha,throttle
from refine_attachment import component
from refine_fit import Skin
from refine_polish import load_surface
from refine_source import ROOT,ASSETS,PixelCentre,discover,output_folder
from refine_suite import verified
from rig_gltf import read_mesh


def errors(source,model,body,zone):
    """Optimistic IoU if the body stays opaque and only the region in zone may change."""
    if np.any(body&~model) or np.any(model&~body&~zone):raise ValueError("Invalid wheel envelope")
    extra=model&~source
    missing=source&~model
    masks=[extra&~body,missing&zone,extra&body,missing&~zone]
    added,lost,spare,lack=[int(m.sum()) for m in masks]
    n=int(source.sum())
    if not n:raise ValueError("Empty frame")
    return masks,dict(wheel=added,near=lost,body=spare,far=lack,
                      iou=(n-lack-lost)/(n+spare+added),bound=(n-lack)/(n+spare))


def region(xyz,groups,basis,orbit):
    """One conservative outline per wheel, enclosing the full motion, with three pixels of margin."""
    area=Image.new("L",(orbit.canvas_size,)*2)
    draw=ImageDraw.Draw(area)
    for ids in groups:
        points=(xyz[:,ids].reshape(-1,3)/orbit.meters_per_pixel)@basis[:2].T+orbit.anchor
        indices=ConvexHull(points).vertices
        draw.polygon([tuple(map(int,v)) for v in np.rint(points[indices])],fill=255)
    return np.asarray(area.filter(ImageFilter.MaxFilter(7)))>0


COLORS=["#ff6990","#78f0c5","#f5b657","#64a7ff"]


def sheet(dest,name,shots,report):
    image=Image.new("RGB",(1570,224+362*len(shots)),"#0d1620")
    pen=ImageDraw.Draw(image)
    pen.text((34,20),"Где расходятся силуэты колесницы",font=font(31,True),fill="#f3f6fa")
    pen.text((1536,23),name,font=font(23),fill="#aeccdf",anchor="ra")
    pen.text((34,74),"Доля всех расхождений по 32 ракурсам и полному циклу",font=font(20),fill="#b7c8dc")
    for x,label,k,color in zip((34,393,825,1179),("Лишнее на колёсах","Пробел у колеса","Лишнее на остальном","Пробел вдали от колёс"),
                                ("wheel","near","body","far"),COLORS):
        pen.rectangle((x,122,x+16,138),fill=color)
        pen.text((x+28,130),f'{label}   {report["fraction"][k]:.1%}',font=font(19,True),fill="#dbe4f3",anchor="lm")
    for x,title in zip([395,850,1305],["Оригинал","Модель","Разница"]):
        pen.text((x,189),title,font=font(21,True),fill="#e1eaf2",anchor="mm")
    import PIL.ImageColor
    for i,(d,p,a,b,masks,row) in enumerate(shots):
        top=216+362*i
        pen.line((34,top,1536,top),fill="#45546a")
        pen.text((35,top+78),f"D{d:02}",font=font(26,True),fill="#e3edf6")
        pen.text((35,top+123),f"Фаза {p+1}",font=font(20),fill="#a7bed1")
        pen.text((35,top+170),f'{row["iou"]:.2%}',font=font(21,True),fill="#dcecf2")
        pen.text((35,top+220),"Предел",font=font(18),fill="#9aadc6")
        pen.text((35,top+252),f'{row["bound"]:.2%}',font=font(21,True),fill="#88dfce")
        union=(a[:,:,3]>127)|(b[:,:,3]>127)
        delta=np.zeros_like(a)
        delta[union]=(56,74,93,255)
        for mask,color in zip(masks,COLORS):delta[mask]=(*PIL.ImageColor.getrgb(color),255)
        y,x=np.where(union)
        box=(int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1))
        factor=min(439/(box[2]-box[0]),328/(box[3]-box[1]))
        for x,pic in zip((395,850,1305),(a,b,delta)):
            tile=Image.fromarray(pic).crop(box)
            tile=tile.resize((round(tile.width*factor),round(tile.height*factor)),Image.Resampling.NEAREST)
            image.paste(tile,(x-tile.width//2,top+181-tile.height//2),tile)
    image.save(dest/"breakdown.png")


def run(case,version):
    src=output_folder(*case.split("/"))
    dest=output_folder(version,src.name)
    if dest.exists():raise FileExistsError(dest)
    if not verified(src):raise ValueError("Unverified model")
    seq=PixelCentre(discover(ASSETS)[src.name])
    o=seq.orbit
    record=json.loads((src/"report.json").read_bytes())
    if record["angle"]!=30 or record["registration"]!=json.loads(json.dumps(seq.manifest())):
        raise ValueError("Changed registration")
    scores=np.asarray(json.loads((src/"scores.json").read_bytes())["values"])[:,:,1]
    lib=native(ROOT)
    xyz,faces,uv,tex,_=playback(src/"walk.glb")
    mesh=load_surface(src,o.meters_per_pixel)
    skin=Skin.load(src/"skin.npz")
    rest=read_mesh(src/"walk.glb")[0]
    dist,mapping=cKDTree(mesh.vertices).query(rest/o.meters_per_pixel)
    if dist.max()>.0004 or len(np.unique(mapping))!=len(mesh.vertices):raise ValueError("Invalid weld")
    groups=[np.flatnonzero(np.isin(mapping,component(mesh,skin,j))) for j in ("Wheel.R","Wheel.L")]
    wheel=np.zeros(len(rest),np.uint8)
    wheel[np.concatenate(groups)]=1
    if np.ptp(wheel[faces],axis=1).any():raise ValueError("Mixed triangles")
    body_faces=np.ascontiguousarray(faces[wheel[faces[:,0]]==0])
    labels=np.column_stack([wheel,wheel]).astype(np.float32)
    lookup=np.array([[[0,0,0],[255,0,0]],[[0,255,0],[255,255,0]]],np.uint8)
    rows=[]
    shots=[]
    targets=list(dict.fromkeys([record["after"]["view"],0,4,8,16,24]))[:4]
    for d in range(32):
        basis=o.basis(d,30)
        zone=region(xyz,groups,basis,o)
        for p,frame in enumerate(xyz):
            v=frame/o.meters_per_pixel@basis.T
            v[:,:2]+=o.anchor
            a=np.asarray(seq.frame(d,p))
            b=render(lib,v,faces,uv,tex,o.canvas_size)
            marker=render(lib,v,faces,labels,lookup,o.canvas_size)
            body=render(lib,v,body_faces,labels,lookup,o.canvas_size)[:,:,3]>127
            original=a[:,:,3]>127
            model=b[:,:,3]>127
            if not np.array_equal(marker[:,:,3],b[:,:,3]):raise ValueError("Projection mismatch")
            masks,info=errors(original,model,body,zone)
            visible=marker[:,:,0]>127
            same=original&model
            error=np.abs(a[:,:,:3].astype(np.int16)-b[:,:,:3]).sum(2)
            if (abs(info["iou"]-scores[d,p,0])>1.e-7 or
                    abs(error[same].mean()/3-scores[d,p,2])>1.e-5):raise ValueError("Stale source frame")
            info.update(view=d,phase=p)
            for key,sel in [("wheel",visible),("body",~visible)]:
                use=sel&same
                info[key+"_rgb"]=int(error[use].sum())
                info[key+"_pixels"]=int(use.sum())
            rows.append(info)
            if d in targets and p==record["after"]["phase"]:shots.append((d,p,a,b,masks,info))
        if d%8==7:print("Measured",d+1,flush=True)
    stats={key:sum(row[key] for row in rows) for key in ("wheel","near","body","far")}
    fraction={k:v/sum(stats.values()) for k,v in stats.items()}
    mae={k:sum(r[k+"_rgb"] for r in rows)/max(1,3*sum(r[k+"_pixels"] for r in rows)) for k in ("body","wheel")}
    result=dict(case=case,glb=sha(src/"walk.glb"),frames=len(rows),errors=stats,fraction=fraction,mae=mae,
                mean=float(np.mean([r["iou"] for r in rows])),bound=float(np.mean([r["bound"] for r in rows])),
                margin_px=3,shown=[[d,p] for d,p,*_ in shots])
    print(result,flush=True)
    dest.mkdir(parents=True)
    sheet(dest,src.name,shots,result)
    save(dest/"breakdown.json",dict(**result,values=rows,preview=sha(dest/"breakdown.png")))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("case")
    parser.add_argument("--version",required=True)
    throttle(1)
    run(**vars(parser.parse_args()))