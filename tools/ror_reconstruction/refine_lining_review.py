"""Show the inside before and after detaching the occupant, with separate exterior checks."""
import argparse

import numpy as np
from PIL import Image,ImageDraw

from night_hull import render,native
from night_review import font
from night_worker import save,sha,throttle
from refine_cart_gallery import UNITS
from refine_cart_palette_review import BG,WHITE,MUTED,GREEN,AMBER
from refine_detach_review import load,model,fit,projection
from refine_lining import strips
from refine_source import ROOT,discover,ASSETS,output_folder
from refine_woodwork import shell,CARTS


def panels(folder,unit,lib):
    name=unit.name
    info=load(folder/"colour.json")
    record=load(folder/"split.json")
    seq,positions,(assembly,cart,_),proof=model(folder,unit)
    ids,faces,uv,after,tags=cart
    before=assembly[3]
    src=output_folder(info["rig"],name)
    with np.load(src/"standing.npz") as parts,np.load(src/"correction.npz") as pack:
        base=pack["base"]
        registered=base[parts["roles"]=="Body"]
    wall=faces[tags=="Painted box"]
    chosen,local=np.unique(wall,return_inverse=True)
    local=local.reshape(wall.shape)
    uv=np.ascontiguousarray(uv[chosen])
    xyz=base[ids[chosen]]
    if np.max(np.abs(positions[:,ids[chosen]]-xyz))>.0005:raise ValueError("Moving wall")
    grid,mask=strips(registered,xyz,local,shell(CARTS[name]))
    outer=np.ascontiguousarray(local[~mask],np.int32)
    inner=np.ascontiguousarray(local[mask],np.int32)
    def draw(q,f,tex,side):
        return render(lib,q,f,uv,tex,side)
    samples=0
    for d in range(32):
        q=xyz@seq.orbit.basis(d,30).T
        q[:,:2]=q[:,:2]*2.+256.
        a,b=[draw(q,outer,tex,512) for tex in (before,after)]
        if not np.array_equal(a,b) or not np.any(a[:,:,3]):
            raise ValueError(f"Outside texture changed in view {d}")
        samples+=int((a[:,:,3]>0).sum())
    width,height=770,125
    coords=np.column_stack([grid[:,0]*width/70.-.5,(1.-grid[:,1])*height-.5,np.ones(len(grid))])
    strips_rgb=[draw(coords,inner,tex,width)[:height] for tex in (before,after)]
    if not all(np.all(im[:,:,3]) for im in strips_rgb):raise ValueError("Gap in unwrapped panels")
    lining=record["lining"]
    if (lining["changed"]<1000 or np.sum((before!=after).any(2))!=record["changed"]+lining["changed"]):
        raise ValueError("Unaccounted change in empty model")
    def picture(angle,elevation,tex,front=False):
        q=xyz@projection(angle,elevation).T
        center,dimensions=fit(q[None])
        scale=min(321./dimensions[0],299./dimensions[1])
        q[:,:2]=((q[:,:2]-center)*scale+166.)*2.-.5
        tri=outer if front else np.ascontiguousarray(local,np.int32)
        return Image.fromarray(draw(q,tri,tex,664)).resize((332,332),Image.Resampling.LANCZOS)
    views=[picture(270.,50.,tex) for tex in (before,after)]
    views.append(picture(38.,9.,after,True))
    report=dict(source=proof,lining=lining,views=32,samples=samples)
    return views,[Image.fromarray(row) for row in strips_rgb],report


def review(edition):
    folder=output_folder(edition,"chariot").parent
    dest=folder/"lining.png"
    if dest.exists() or (folder/"lining.json").exists():raise FileExistsError(dest)
    lib=native(ROOT)
    units=discover(ASSETS)
    page=Image.new("RGB",(1920,1210),BG)
    pen=ImageDraw.Draw(page)
    pen.text((30,18),"Крашеный короб  /  Внутренняя сторона",fill=WHITE,font=font(33,True))
    pen.text((1886,40),"Снаружи проверены все 32 ракурса каждой модели",anchor="rm",fill=MUTED,font=font(21))
    pen.line((28,72,1892,72),fill="#456076",width=2)
    for x,label,col in [(192,"Из сборки",WHITE),(562,"Без возницы",GREEN),
                         (1124,"Развёртка внутренней стенки",WHITE),(1710,"Снаружи без изменений",MUTED)]:
        pen.text((x,104),label,font=font(24,True),anchor="mm",fill=col)
    data={}
    for i,(name,title) in enumerate(UNITS.items()):
        y=128+i*338
        views,rows,record=panels(folder/name,units[name],lib)
        data[name]=record
        if i:pen.line((25,y,1895,y),fill="#354b60")
        for x,im in zip((192,562,1710),views,strict=True):page.paste(im,(x-166,y+5),im)
        pen.text((1124,y+22),title,anchor="mm",fill=WHITE,font=font(20,True))
        for j,row in enumerate(rows):
            top=y+44+j*141
            page.paste(row,(739,top),row)
            pen.rectangle((739,top,823,top+27),fill=BG)
            pen.text((746,top+13),("До","После")[j],font=font(18,True),fill=(AMBER,GREEN)[j],anchor="lm")
        print(name,record["samples"],record["lining"],flush=True)
    pen.line((27,1147,1893,1147),fill="#456076",width=2)
    pen.text((30,1179),"Скрытые участки восстановлены по боковинам. Слева одна и та же геометрия с текстурами из общей сборки и отдельного файла пустой колесницы.",
             fill=MUTED,font=font(21),anchor="lm")
    page.save(dest)
    save(folder/"lining.json",dict(files={dest.name:sha(dest)},units=data))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("edition")
    args=parser.parse_args()
    throttle(1)
    review(args.edition)