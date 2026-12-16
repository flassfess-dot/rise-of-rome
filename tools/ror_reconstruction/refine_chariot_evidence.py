"""Show cross-action occlusion at sprite resolution in registered, untracked crops."""
import argparse
import numpy as np
from PIL import Image,ImageDraw

from night_review import font
from night_worker import save,sha
from refine_actions import Clip
from refine_asset_gallery import NAMES
from refine_silhouette_fit import read
from refine_source import ASSETS,discover,output_folder,PixelCentre
from refine_tail_detail import BACKGROUND,LINE,TEXT,DIM,HIGHLIGHT,AMBER

UNITS=("chariot_archer","chariot","scythed_chariot")
SHOTS=(("walk","Ходьба",29),("idle","Ожидание",29),("attack","Атака",29),("death","Начало падения",4))


def sheet(samples,d):
    page=Image.new("RGB",(1856,1716),BACKGROUND)
    pen=ImageDraw.Draw(page)
    pen.text((36,22),"Что открывается в других анимациях",TEXT,font=font(43,True))
    pen.text((1820,30),f"Ракурс D{d:02}   /   ×3",HIGHLIGHT,font=font(32,True),anchor="ra")
    pen.text((36,84),"Исходные спрайты игры. У всех фрагментов один масштаб и одна точка привязки.",DIM,font=font(26))
    pen.line((36,140,1820,140),LINE,width=2)
    for j,(_,title,t) in enumerate(SHOTS):
        x=36+450*j
        pen.text((x,161),title,TEXT,font=font(30,True))
        pen.text((x+432,167),f"Кадр {t+1}",DIM,font=font(23),anchor="ra")
    for i,name in enumerate(UNITS):
        y=219+i*478
        pen.text((36,y),NAMES[name],HIGHLIGHT,font=font(25,True))
        for j,(key,_,t) in enumerate(SHOTS):
            x=36+450*j
            im=samples[name,key,d]
            if im.size!=(144,134):raise ValueError("Check registration")
            r=im.resize((432,402),Image.Resampling.NEAREST)
            pen.rectangle((x,y+40,x+431,y+441),fill="#44566b")
            page.paste(r,(x,y+40),r)
    pen.text((36,1649),"Сравнивайте просветы, форму хвоста и блики на раме. У каждого действия свой отсчёт времени.",
             AMBER,font=font(24))
    return page


def run(catalog,dest):
    rec=read(catalog/"catalog.json")["files"]
    units=discover(ASSETS)
    views=[16,0,15,1]
    samples={}
    sources=[]
    for name in UNITS:
        unit=units[name]
        walk=PixelCentre(unit)
        for key,_,t in SHOTS:
            record,=[a for a in rec if a["name"]==name and a["action"]==key]
            clip=Clip(record,unit)
            if t>=clip.period:raise ValueError("Frame unavailable")
            for d in views:
                frame=clip.crop(d,t,(-72,-127),(144,134))
                if key=="walk":
                    x,y=np.int32(np.array(walk.orbit.anchor)+.5)-[72,127]
                    orig=walk.frame(d,t).crop((x,y,x+144,y+134))
                    if not np.array_equal(orig,frame):raise ValueError("Check walk registration")
                samples[name,key,d]=frame
            sources.append(dict(unit=name,action=key,phase=t+1,source=record["sha256"]))
    dest.mkdir(parents=True,exist_ok=False)
    for d in views:sheet(samples,d).save(dest/f"D{d:02}.png")
    save(dest/"evidence.json",dict(sources=sources,views=views,files={p.name:sha(p) for p in dest.glob("*.png")}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("output")
    args=parser.parse_args()
    run(output_folder(args.catalog,"actions"),output_folder(args.output,"chariots"))