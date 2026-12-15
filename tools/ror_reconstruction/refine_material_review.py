"""Render a pair of GLBs with identical light and project source pixels for the error report."""
import argparse
import json
import subprocess

import numpy as np
from PIL import Image,ImageDraw

from night_hull import native,render
from night_review import playback,font
from night_worker import BLENDER,throttle,save,sha,HERE
from refine_source import ROOT,discover,ASSETS,PixelCentre,output_folder
from refine_rim_review import focus
from rig_gltf import read_glb,accessor
from sprites import palette


def draw(folder,shots):
    w,h=1400,1536
    im=Image.new("RGB",(w,h),"#0d1620")
    pen=ImageDraw.Draw(im)
    pen.text((32,28),"Колесо   /   Проверка материала","#eef3f6",font(31,True))
    pen.text((1366,35),"Blender Cycles    /    Свет по игровой анимации, одинаковый для обеих моделей","#abd3e4",font(19),anchor="ra")
    pen.line((32,82,1368,82),"#344353")
    for i,caption in enumerate(["Спрайт игры","Исходный GLB","Новый материал"]):
        x=343+408*i
        pen.text((x,119),caption,["#eef3f6","#abd3e4","#7ee7c0"][i],font(24,True),anchor="mm")
    for j,rec in enumerate(shots):
        d,p=rec["d"],rec["p"]
        y=152+326*j
        pen.text((77,y+139),f"D{d:02}","#eef3f6",font(23,True),anchor="mm")
        pen.text((77,y+176),f"Фаза {p+1}","#abd3e4",font(17),anchor="mm")
        for i,stem in enumerate(["game","fitted_0","fitted_1"]):
            x=343+408*i
            pic=Image.open(folder/f"{stem}_{d}_{p}.png").convert("RGBA")
            if not i:
                pic=pic.resize((384,384),Image.Resampling.BICUBIC)
            assert pic.size==(384,384)
            pic=pic.resize((316,316),Image.Resampling.LANCZOS)
            im.paste(pic,(x-158,y),pic)
            if i:pen.line((x-204,y+6,x-204,y+309),"#253342")
        pen.line((32,y+321,1368,y+321),"#273746")
    pen.text((710,1495),"Геометрия и анимация у обеих моделей одинаковы. Справа рендер с отдельными параметрами материала колёс.","#bbccda",font(19),anchor="mm")
    im.save(folder/"fitted.png")
    print(sha(folder/"fitted.png"))


def measure(folder,shots,unseen=False):
    tag="control" if unseen else "fitted"
    name="chariot_archer"
    model=folder/"walk.glb"
    seq=PixelCentre(discover(ASSETS)[name])
    o=seq.orbit
    lib=native(ROOT)
    tree,data=read_glb(model)
    a=tree["meshes"][0]["primitives"][0]["attributes"]
    material=accessor(tree,data,a["TEXCOORD_1"])
    tex=np.asarray([[[0,0,0],[255,0,0]],[[0,255,0],[255,255,0]]],np.uint8)
    X,F,_,_,_=playback(model)
    pal=palette(seq.unit.palettes[0])[:,:3]
    code=np.array([65536,256,1])
    stats=[]
    items=[]
    for rec in shots:
        d,p=rec["d"],rec["p"]
        m=o.basis(d,30)
        V=X[p]/o.meters_per_pixel@m.T
        V[:,:2]+=o.anchor
        l,t,right,bottom=focus(name,o,d)
        chart=render(lib,V,F,material,tex,o.canvas_size)[t:bottom,l:right]
        ref=np.array(seq.frame(d,p))[t:bottom,l:right]
        before,after=[np.array(Image.open(folder/f"{tag}_{i}_{d}_{p}.png").convert("RGBA").resize((120,120),Image.Resampling.BOX)) for i in [0,1]]
        R=chart[:,:,0]*(50./255.)
        keep=((chart[:,:,1]<110)&(chart[:,:,3]==255)&(ref[:,:,3]>127)&(before[:,:,3]>243)&(after[:,:,3]>243)&np.isin(ref[:,:,:3]@code,pal@code))
        row=np.column_stack([R[keep],ref[keep,:3],before[keep,:3],after[keep,:3]])
        items.append(row)
        print("angle",d,len(row))
    def score(rows,tag):
        for name,q in [("all",rows),("rim",rows[rows[:,0]>=43.]),("spoke",rows[(rows[:,0]>10.)&(rows[:,0]<38.)])]:
            samples=q[:,1:].reshape(-1,3,3)
            lum=samples@[.2126,.7152,.0722]
            mae=np.abs(samples[:,1:]-samples[:,:1]).mean((0,2))
            rmse=np.mean(np.square(samples[:,1:]-samples[:,:1]),(0,2))**.5
            quantile=np.percentile(lum,[50,98],0)
            print(tag,name,len(q),"mae",mae.round(2),"rmse",rmse.round(2),"median",quantile[0].round(1),"p98",quantile[1].round(1))
            stats.append(dict(set=tag,part=name,count=len(q),mae=mae.tolist(),rmse=rmse.tolist(),luma=quantile.tolist()))
    if unseen:
        by_view=[]
        for shot,features in zip(shots,items,strict=True):
            if not len(features):continue
            rgb=features[:,1:].reshape(-1,3,3)
            errors=np.abs(rgb[:,1:]-rgb[:,:1]).mean((0,2))
            by_view.append(dict(d=shot["d"],p=shot["p"],count=len(features),mae=errors.tolist()))
        if not by_view:raise ValueError("No visible wheel samples")
        errors=np.array([r["mae"] for r in by_view])
        print("directions",len(errors),"improved",int((errors[:,1]<errors[:,0]).sum()),"mean",errors.mean(0))
        score(np.vstack(items),"control")
        save(folder/"control.json",dict(stats=stats,glb=sha(model),views=by_view,
              cameras=sha(folder/"control_cameras.json")))
        return
    score(np.vstack(items),"all")
    score(np.vstack(items[2:]),"D14 and D03")
    save(folder/"comparison.json",dict(stats=stats,glb=sha(model),views=[[r["d"],r["p"]] for r in shots],sha256=sha(folder/"fitted.png")))


def control_views():
    """One deterministic phase per direction outside estimation and the four review frames."""
    return [(d,(13*d+6)%45) for d in range(32) if d not in (0,2,16,18,3,14)]


def review(version,light_version,unseen=False):
    tag="control" if unseen else "fitted"
    name="chariot_archer"
    folder=output_folder(version,name)
    info=json.loads((folder/"material.json").read_bytes())
    src=output_folder(info["source"],name)
    result=folder/("control.json" if unseen else "fitted.png")
    if result.exists():raise FileExistsError(result)
    assert sha(src/"walk.glb")==info["original"] and sha(folder/"walk.glb")==info["glb"]
    seq=PixelCentre(discover(ASSETS)[name])
    o=seq.orbit
    shots=[]
    chosen=control_views() if unseen else [(0,19),(16,19),(14,7),(3,33)]
    for d,p in chosen:
        a=o.basis(d,30)
        axes=a.T@np.diag([1,-1,1])
        assert np.linalg.det(axes)>.999
        crop=focus(name,o,d)
        u,v=np.mean(np.array(crop).reshape(2,2),axis=0)-np.array(o.anchor)-.5
        xyz=a.T@np.array([u,v,700])*o.meters_per_pixel
        if not unseen:seq.frame(d,p).crop(crop).save(folder/f"game_{d}_{p}.png")
        shots.append(dict(axes=axes.tolist(),position=xyz.tolist(),d=d,p=p))

    light=json.loads((output_folder(light_version,name)/"stats.json").read_bytes())
    assert light["glb"]==info["original"]
    save(folder/(tag+"_cameras.json"),dict(low=not info["atlas_unchanged"],half=light["params"][:2],original=str(src/"walk.glb"),shots=shots,ms=seq.unit.ms,span=120*o.meters_per_pixel))
    r=subprocess.run([str(BLENDER),"--background","--factory-startup","--threads","2","--python-exit-code","1","--python",str(HERE/"refine_material_blender.py"),"--",str(folder),tag],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding="utf-8",errors="replace")
    if r.returncode:print(r.stdout[-1500:],flush=True)
    if not r.returncode and "MATCHING_POSITIONS" not in r.stdout:raise ValueError("No Blender proof")
    r.check_returncode()
    if not unseen:draw(folder,shots)
    measure(folder,shots,unseen)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("version")
    parser.add_argument("light_version")
    parser.add_argument("--unseen",action="store_true",help="Check 26 additional views without fitting")
    throttle(1)
    review(**vars(parser.parse_args()))