"""Compare registered rear views with the actual wooden platform shown on its own."""
import argparse

import numpy as np
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree

from night_hull import native,render
from night_review import font
from night_worker import save,sha,throttle
from refine_cabin_review import projection
from refine_cart_gallery import UNITS
from refine_cart_palette_review import painted,BG,WHITE,MUTED,GREEN,AMBER
from refine_source import ASSETS,ROOT,discover,PixelCentre,output_folder
from refine_woodwork import CARTS
from rig_gltf import read_mesh

VIEWS=(24,22,26)
PHASE=5


def frame(src,atlas,seq,c):
    """Use the verified geometry with the embedded colour read from the split assembly."""
    vertices,_,faces,uv,_=read_mesh(src/"walk.glb")
    with np.load(src/"correction.npz") as data,np.load(src/"standing.npz") as pack:
        scale=float(data["scale"])
        dist,order=cKDTree(data["base"]).query(vertices/scale)
        if dist.max()>.0004 or scale!=seq.orbit.meters_per_pixel:raise ValueError("Check seam mapping")
        points=data["points"][PHASE,order]
        deck=pack["roles"][order]=="Deck"
    if np.ptp(deck[faces].astype(int),axis=1).any():raise ValueError("Mixed deck and cabin")
    show=faces[deck[faces[:,0]]]
    if len(show)!=568:raise ValueError("Unexpected platform topology")
    lib=native(ROOT)
    def draw(q,f,n):
        return Image.fromarray(render(lib,q,np.ascontiguousarray(f,np.int32),uv,atlas,n))
    def crop(d):
        o=seq.orbit
        q=points@o.basis(d,30).T
        q[:,:2]+=o.anchor
        return draw(q,faces,o.canvas_size)
    # The same camera, scale and centre are used for both revisions of each platform.
    origin=[0.,(c.front+c.end+3.)*.5,c.z-1.]
    q=(points-origin)@projection(266,60).T*3.1+[180.,180.,0.]
    single=draw(q,show,360).crop((0,60,360,300))
    return crop,single


def sheet(direction):
    canvas=Image.new("RGB",(1920,1080),BG)
    pen=ImageDraw.Draw(canvas)
    pen.text((30,18),"Деревянный настил",font=font(34,True),fill=WHITE)
    pen.text((1890,40),f"Ракурс D{direction:02}    /    Фаза {PHASE+1:02} из 45",font=font(23),fill=MUTED,anchor="rm")
    pen.line((30,74,1890,74),fill="#405469",width=2)
    labels=[("Оригинал",WHITE),("До правки",AMBER),("После правки",GREEN),
            ("Настил до правки",AMBER),("Настил после",GREEN)]
    for i,(tag,ink) in enumerate(labels):
        pen.text((210+i*375,104),tag,font=font(24,True),fill=ink,anchor="mm")
    pen.line((1147,85,1147,1020),fill="#33495a",width=2)
    for i,name in enumerate(["С лучником","Обычная","Серпоносная"]):
        y=133+i*297
        pen.text((30,y),name,font=font(23,True),fill=MUTED)
        pen.line((30,y+280,1890,y+280),fill="#33495a")
    pen.text((30,1044),"Слева показаны одинаковые фрагменты спрайта и двух моделей. Справа вид сверху на отдельный настил без возницы, кузова и рамы.",
             font=font(20),fill=MUTED)
    return canvas


def review(edition,previous):
    dest=output_folder(edition,"chariot").parent
    if edition==previous or (dest/"deck.json").exists():raise ValueError("Choose a fresh comparison")
    sheets={d:sheet(d) for d in VIEWS}
    files={}
    sources={}
    units=discover(ASSETS)
    for j,name in enumerate(UNITS):
        seq=PixelCentre(units[name])
        c=CARTS[name]
        pair=[]
        sources[name]=[]
        for version in (previous,edition):
            src,_,info,atlas=painted(output_folder(version,name),name)
            pair.append(frame(src,atlas,seq,c))
            sources[name].append(info["files"]["assembly.glb"])
        for d,canvas in sheets.items():
            o=seq.orbit
            center=[0.,(c.front+c.end)*.5,c.z+2.]
            left,top=np.rint((o.basis(d,30)@center)[:2]+o.anchor).astype(int)-[60,40]
            area=(left,top,left+120,top+80)
            images=[seq.frame(d,PHASE),*(draw(d) for draw,_ in pair)]
            row=[im.crop(area).resize((360,240),Image.Resampling.NEAREST) for im in images]
            for i,image in enumerate([*row,*(im for _,im in pair)]):
                canvas.paste(image,(30+i*375,167+j*297),image)
    for d,canvas in sheets.items():
        path=dest/f"deck{d:02}.png"
        canvas.save(path)
        files[path.name]=sha(path)
    save(dest/"deck.json",dict(files=files,sources=sources,phase=PHASE,views=list(VIEWS)))
    print("Platforms",files,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("edition")
    parser.add_argument("previous")
    args=parser.parse_args()
    throttle(1)
    review(args.edition,args.previous)