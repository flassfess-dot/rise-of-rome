"""Show what is missing and what protrudes in the same registered source views."""
import argparse
import json

import numpy as np
from PIL import Image,ImageDraw

from night_hull import native
from night_review import font,pairs,playback
from night_worker import save,sha,throttle
from refine_source import ROOT,ASSETS,PixelCentre,discover,output_folder
from refine_suite import verified


def panel(reference,model):
    a=np.asarray(reference.getchannel("A"))>127
    b=np.asarray(model.getchannel("A"))>127
    common=a&b
    mask=np.zeros((*a.shape,4),np.uint8)
    mask[common]=(77,105,129,255)
    mask[a&~b]=(255,188,75,255)
    mask[b&~a]=(255,86,127,255)
    y,x=np.where(a|b)
    box=(int(x.min()),int(y.min()),int(x.max())+1,int(y.max())+1)
    return Image.fromarray(mask),box,dict(iou=int(common.sum())/len(x),source=int(a.sum()),
        missing=int((a&~b).sum()),extra=int((b&~a).sum()))


def render(case,version,directions):
    src=output_folder(*case.split("/"))
    dest=output_folder(version,src.name)
    if dest.exists():raise FileExistsError(dest)
    if not verified(src):raise ValueError("Unverified model")
    seq=PixelCentre(discover(ASSETS)[src.name])
    record=json.loads((src/"report.json").read_bytes())
    if record["registration"]!=json.loads(json.dumps(seq.manifest())):raise ValueError("Registration mismatch")
    lib=native(ROOT)
    data=playback(src/"walk.glb")
    p=record["after"]["phase"]
    scores=np.asarray(json.loads((src/"scores.json").read_bytes())["values"])
    table=[]
    sheet=Image.new("RGB",(1650,184+375*len(directions)),"#0d1620")
    pen=ImageDraw.Draw(sheet)
    pen.text((34,20),"Где расходятся силуэты",font=font(32,True),fill="#f3f6fa")
    pen.text((1610,27),f"{src.name}    /    Фаза {p+1} из {seq.period}",font=font(22),fill="#b2c8d8",anchor="ra")
    for x,label,col in [(35,"Совпадает","#4d6981"),(340,"Нет в модели","#ffbc4b"),(680,"Лишнее в модели","#ff567f")]:
        pen.rectangle((x,88,x+14,102),fill=col)
        pen.text((x+27,96),label,font=font(20),fill="#cfdeea",anchor="lm")
    for x,label in [(420,"Оригинал"),(900,"Модель"),(1380,"Разница")]:
        pen.text((x,149),label,font=font(22,True),fill="#e1eaf2",anchor="mm")
    for index,d in enumerate(directions):
        images=next(item for t,item in enumerate(pairs(lib,seq,data,record["angle"],d)) if t==p)
        delta,box,info=panel(*images)
        if abs(info["iou"]-scores[d,p,1,0])>1.e-7:raise ValueError("Changed projection")
        table.append(dict(direction=d,**info))
        top=180+375*index
        pen.line((30,top,1620,top),fill="#314151")
        pen.text((35,top+96),f"D{d:02}",font=font(26,True),fill="#e3edf6")
        pen.text((35,top+142),f'{info["iou"]:.2%}',font=font(23),fill="#91dcd0")
        pen.text((35,top+205),f'− {info["missing"]}',font=font(23),fill="#ffbc4b")
        pen.text((35,top+242),f'+ {info["extra"]}',font=font(23),fill="#ff567f")
        factor=min(448/(box[2]-box[0]),337/(box[3]-box[1]))
        for x,img in zip([420,900,1380],[*images,delta]):
            tile=img.crop(box)
            tile=tile.resize((round(tile.width*factor),round(tile.height*factor)),Image.Resampling.NEAREST)
            sheet.paste(tile,(x-tile.width//2,top+187-tile.height//2),tile)
    dest.mkdir(parents=True)
    sheet.save(dest/"compare.png")
    save(dest/"compare.json",dict(case=case,glb=sha(src/"walk.glb"),frame=p,views=table))
    print(dest,table)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("case")
    parser.add_argument("version")
    parser.add_argument("--views",nargs="+",type=int,choices=range(32),default=[0,16,12,24])
    args=parser.parse_args()
    throttle(2)
    render(args.case,args.version,args.views)