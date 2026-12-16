"""Show what is visible at sprite scale and what is covered by the chariot."""
import argparse

import numpy as np
from PIL import Image,ImageDraw

from night_hull import native,render
from night_review import font
from night_worker import save,sha,throttle
from refine_cabin_review import projection
from refine_cart_gallery import UNITS
from refine_cart_palette_review import BG,WHITE,MUTED,GREEN,AMBER
from refine_detach_review import model
from refine_source import ASSETS,ROOT,discover,output_folder
from refine_woodwork import CARTS

VIEWS=(0,4,8,12,16,20,24,28)
PHASE=5


def sheet(direction):
    canvas=Image.new("RGB",(1920,1080),BG)
    pen=ImageDraw.Draw(canvas)
    pen.text((30,18),"Одежда, ноги и обувь возницы",font=font(34,True),fill=WHITE)
    pen.text((1890,40),f"Ракурс D{direction:02}    /    Фаза {PHASE+1:02} из 45",font=font(23),fill=MUTED,anchor="rm")
    pen.line((30,74,1890,74),fill="#405469",width=2)
    labels=[("Оригинал",WHITE),("Сборка до",AMBER),("Сборка после",GREEN),
            ("Возница до",AMBER),("Возница после",GREEN)]
    for i,(tag,ink) in enumerate(labels):
        pen.text((210+i*375,104),tag,font=font(24,True),fill=ink,anchor="mm")
    pen.line((1147,85,1147,1020),fill="#33495a",width=2)
    for i,title in enumerate(["С лучником","Обычная","Серпоносная"]):
        y=131+i*297
        pen.text((30,y),title,font=font(22,True),fill=MUTED)
        pen.line((30,y+282,1890,y+282),fill="#33495a")
    pen.text((30,1044),"Слева один участок игрового кадра с увеличением в три раза. Справа возница отдельно, камера опущена ниже. Скрытые места восстановлены приблизительно.",
             font=font(20),fill=MUTED)
    return canvas


def crops(lib,data,origin,d):
    seq,positions,models,_=data
    full,_,driver=models
    o=seq.orbit
    def draw(part,coords,n):
        ids,f,uv,tex,_=part
        return Image.fromarray(render(lib,coords[ids],f,uv,tex,n))
    q=positions[PHASE]@o.basis(d,30).T
    q[:,:2]+=o.anchor
    xy=np.rint((o.basis(d,30)@origin)[:2]+o.anchor).astype(int)
    area=tuple(np.r_[xy-[60,42],xy+[60,42]])
    game=draw(full,q,o.canvas_size)
    views=[im.crop(area).resize((360,252),Image.Resampling.NEAREST) for im in (seq.frame(d,PHASE),game)]
    points=(positions[PHASE]-origin)@projection(d*11.25,8.).T
    points[:,:2]=points[:,:2]*8.8+[540.,378.]
    detail=draw(driver,points,1080).crop((0,0,1080,756))
    return views[0],views[1],detail.resize((360,252),Image.Resampling.LANCZOS)


def review(edition,previous):
    dest=output_folder(edition,"chariot").parent
    if edition==previous or (dest/"drivers.json").exists():raise ValueError("Choose a fresh comparison")
    sheets={d:sheet(d) for d in VIEWS}
    files={}
    sources={}
    drivers={}
    units=discover(ASSETS)
    lib=native(ROOT)
    for j,name in enumerate(UNITS):
        c=CARTS[name]
        pair=[model(output_folder(version,name),units[name]) for version in (previous,edition)]
        sources[name]=[data[-1]["assembly"] for data in pair]
        drivers[name]=[data[-1]["files"]["driver.glb"] for data in pair]
        a,b=[data[1][:,data[2][2][0]] for data in pair]
        if a.shape!=b.shape or np.max(np.abs(a-b))>.001:
            raise ValueError("Expected identical driver poses")
        center=np.array([-5.,.5*(c.front+c.end),c.z+35.5])
        for d,canvas in sheets.items():
            ref,old,left=crops(lib,pair[0],center,d)
            _,new,right=crops(lib,pair[1],center,d)
            for i,image in enumerate([ref,old,new,left,right]):
                canvas.paste(image,(30+i*375,158+j*297),image)
    for d,canvas in sheets.items():
        path=dest/f"drivers{d:02}.png"
        canvas.save(path)
        files[path.name]=sha(path)
    save(dest/"drivers.json",dict(files=files,sources=sources,drivers=drivers,phase=PHASE,views=list(VIEWS)))
    print("Drivers",len(files),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("edition")
    parser.add_argument("previous")
    args=parser.parse_args()
    throttle(1)
    review(args.edition,args.previous)