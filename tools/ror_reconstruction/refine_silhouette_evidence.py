"""Cross-camera evidence for phase discrepancies, using only original sprite sheets."""
import argparse
import numpy as np
from PIL import Image,ImageDraw
import torch

from night_review import font
from night_worker import save
from refine_asset_diagnose import Support
from refine_asset_gallery import NAMES
from refine_cart_views import light
from refine_contours import Kernels
from refine_source import ASSETS,PixelCentre,discover,output_folder

CARRIERS=("villager_fisher_carry","villager_miner_carry_gold","villager_miner_carry_stone",
          "villager_hunter_carry","villager_lumber_carry","villager_forager_carry","villager_farmer_carry")
SHIFTS=(0,-1,1,-2,2)


def extent(mask):
    col=np.flatnonzero(mask.any(0))
    if not len(col):raise ValueError("Missing subject")
    return int(col[-1]-col[0])


def report(k,unit):
    seq=PixelCentre(unit)
    if seq.period!=45 or seq.shift or seq.manifest()["omitted"]:raise ValueError("Check source registration")
    support=Support(k,seq)
    rows=[]
    for d in (0,16):
        for p in range(seq.period):
            source=seq.frame(d,p)
            mask=np.asarray(source.getchannel("A"))>127
            counts=[]
            for shift in (SHIFTS if d==0 else (0,)):
                # Omit the query camera itself. No image or rig is re-timed.
                votes=support.votes(d,(p+shift)%seq.period,mask)
                counts.append([int((votes>=t).sum()) for t in (1,3,6)])
            rows.append(dict(direction=d,phase=p+1,visible=int(mask.sum()),width=extent(mask),conflicts=counts))
    v=np.asarray([r["conflicts"] for r in rows[:45]])
    ref=np.asarray([r["conflicts"][0] for r in rows[45:]])
    delta=np.abs(np.array([r["width"] for r in rows[:45]])-[r["width"] for r in rows[45:]])
    worst=int(np.argmax(v[:,0,1]))
    curve=v[:,:,1]
    best=np.argmin(curve,1)
    item=dict(source=seq.manifest(),rows=rows,max_width_gap=int(delta.max()),opposite=int(ref[:,1].sum()),
              main=int(curve[:,0].sum()),worst=worst+1,peak=int(curve[worst,0]),
              fixed=curve.sum(0).tolist(),variable=int(curve.min(1).sum()),
              phases=[(p+1,SHIFTS[j]) for p,j in enumerate(best) if j and curve[p,0]-curve[p,j]>=10])
    print(unit.name,{k:v for k,v in item.items() if k not in ("source","rows")},flush=True)
    mask=np.asarray(seq.frame(0,worst).getchannel("A"))>127
    labels=support.votes(0,worst,mask)
    canvas=np.zeros((*mask.shape,4),np.uint8)
    canvas[mask]=np.array([92,115,140,255])
    y,x=np.where(mask)
    for count,color in ((3,[255,190,84,255]),(6,[247,98,124,255])):
        canvas[y[labels>=count],x[labels>=count]]=color
    return item,[seq.frame(d,worst) for d in (31,0,1,16)]+[Image.fromarray(canvas)]


def collect(output):
    dest=output_folder(output,"evidence")
    dest.mkdir(parents=True,exist_ok=False)
    units=discover(ASSETS)
    k=Kernels()
    records={}
    page=Image.new("RGB",(1830,1880),"#10161f")
    pen=ImageDraw.Draw(page)
    pen.text((28,20),"Где расходятся игровые ракурсы",font=font(35,True),fill="#f0f5ff")
    pen.text((28,73),"На каждой строке показана одна фаза из исходных спрайтов. Трёхмерная модель в проверке не участвует.",font=font(22),fill="#b1c6da")
    for j,title in enumerate(["D31","D00","D01","D16","Проверка D00"]):
        pen.text((540+280*j,130),title,font=font(23,True),fill="#71ead2",anchor="mm")
    for i,name in enumerate(CARRIERS):
        info,tiles=report(k,units[name])
        records[name]=info
        torch.cuda.empty_cache()
        y=160+231*i
        row=info["rows"][info["worst"]-1]
        pen.text((26,y+43),NAMES[name],font=font(23,True),fill="#eff6ff")
        pen.text((26,y+91),f'Фаза {info["worst"]:02} из 45',font=font(21),fill="#b0c5d9")
        pen.text((26,y+133),f'Спорных пикселей    {info["peak"]} из {row["visible"]}',font=font(18),fill="#ffcc78")
        rect=np.asarray([im.getbbox() for im in tiles])
        x0,y0=rect[:,:2].min(0)
        x1,y1=rect[:,2:].max(0)
        scale=min(254/(x1-x0),204/(y1-y0))
        for j,im in enumerate(tiles):
            cx=540+280*j
            pen.rounded_rectangle((cx-136,y,cx+136,y+222),8,fill="#223040")
            pic=im.crop((x0,y0,x1,y1)).resize((round((x1-x0)*scale),round((y1-y0)*scale)),Image.Resampling.NEAREST)
            page.paste(pic,(cx-pic.width//2,y+111-pic.height//2),pic)
    pen.text((26,1794),"В последнем столбце отмечены пиксели, для которых даже при допуске в 2 пикселя не нашлась общая точка по всем камерам.",font=font(21),fill="#eef5ff")
    pen.text((26,1834),"Жёлтый означает конфликт с 3–5 камерами, красный — с 6 и более. Проверка дискретна. Причину расхождения она не устанавливает.",font=font(21),fill="#b1c6da")
    page.save(dest/"profiles.png")
    save(dest/"source.json",dict(shifts=SHIFTS,thresholds=[1,3,6],dilation=2,units=records))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output")
    args=parser.parse_args()
    light()
    collect(args.output)