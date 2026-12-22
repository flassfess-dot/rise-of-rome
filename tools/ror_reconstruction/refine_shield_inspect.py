"""Show the parts from the decoded GLB, including the occluded side of the grip."""
import numpy as np
from PIL import Image,ImageDraw
from night_review import font,playback
from night_hull import render,native
from refine_pilot_review import GREEN,SOFT,DARK,TXT,PANEL
from refine_shield_fit import ROOT, OUT, SOURCE, ASSETS, PixelCentre, discover, face_pass, visible
from refine_shield_geometry import unit


def tile(lib,m,view,origin,width,selector=None,flat=False):
    poses,faces,uv,rgb,_=m
    v=poses[10]
    tri=faces if selector is None else faces[selector]
    p=(v-origin)@view.T
    p[:,:2]=p[:,:2]*1080/width+540
    if flat:
        a,b,c=v[tri].transpose(1,0,2)
        normals=unit(np.cross(b-a,c-a))
        avg=np.zeros_like(v)
        for corner in tri.T:np.add.at(avg,corner,normals)
        light=unit(np.array([-.44,-.68,.64]))@view
        intensity=(avg@light)/np.maximum(np.linalg.norm(avg,axis=1),1.e-10)
        value=.24+.69*np.maximum(0,intensity)
        uv=np.column_stack([value,value]).astype(np.float32)
        rgb=(np.linspace(0,1,128)[None,:,None]*np.ones((128,1,1))*[211,228,244]).astype(np.uint8)
    return Image.fromarray(render(lib,p,np.ascontiguousarray(tri),uv,rgb,1080)).resize((502,502),Image.Resampling.LANCZOS)


def show():
    lib=native(ROOT)
    o=PixelCentre(discover(ASSETS)["longsword"]).orbit
    old,new=[playback(k) for k in (SOURCE,OUT/"walk.glb")]
    start=int(np.load(OUT/"parts.npz")["plate_start"])
    indices=np.arange(len(new[1]))
    pose=np.load(OUT/"posed.npz")
    grip=pose["centres"][10,3]
    centre=np.array([.146,-.107,1.128])
    page=Image.new("RGB",(1620,1290),DARK)
    pen=ImageDraw.Draw(page)
    pen.text((30,18),"Мечник с длинным мечом",font=font(36,True),fill=TXT)
    pen.text((1590,28),"Геометрия   /   Фаза 11 из 30",font=font(24),fill=GREEN,anchor="ra")
    pen.line((30,80,1590,80),fill=PANEL,width=3)
    views=[
        ("До правки",old,17,centre,1.06,None,True),
        ("После правки",new,17,centre,1.06,None,True),
        ("Со скрытым щитом",new,14,centre,1.06,indices<start,True),
        ("Щит снаружи",new,9,grip,.97,indices>=start,False),
        ("Изнутри с рукоятью",new,22,grip,.97,indices>=start,False),
        ("Хват в сборе",new,18,grip+np.array([.105,.075,.062]),.53,None,False)]
    for i,(label,m,d,c,width,mask,flat) in enumerate(views):
        x=24+(i%3)*530
        y=105+(i//3)*582
        pen.text((x+253,y),label,font=font(25,True),fill=GREEN if i in (1,4) else TXT,anchor="ma")
        pen.rounded_rectangle((x,y+48,x+505,y+554),radius=15,fill=PANEL)
        tile_rgba=tile(lib,m,o.basis(d,12 if i<5 else 27),c,width,mask,flat)
        page.paste(tile_rgba,(x+2,y+50),tile_rgba)
    page.save(OUT/"inspection.png",compress_level=3)


def gallery():
    """Expose the actual selected projection before rim extension, not a synthetic mask."""
    o=PixelCentre(discover(ASSETS)["longsword"]).orbit
    lib=native(ROOT)
    data=playback(SOURCE)
    selected=np.load(OUT/"motion.npz")["selected"]
    buffers=face_pass(data[1])
    sheet=Image.new("RGB",(1960,1360),DARK)
    pen=ImageDraw.Draw(sheet)
    pen.text((30,22),"Маска щита до восстановления",fill=TXT,font=font(37,True))
    pen.text((1930,28),"P3-SAM   /   32 ракурса   /   Фаза 11",fill=GREEN,font=font(29),anchor="ra")
    pen.text((30,81),"Бирюзовым выделены видимые грани выбранной маски на прежней модели. Пропуски по краю здесь ещё сохранены.",
             fill=SOFT,font=font(23))
    for d in range(32):
        p=data[0][10]/o.meters_per_pixel@o.basis(d,30).T
        p[:,:2]+=o.anchor
        p*=2
        idx=visible(lib,p,buffers,o.canvas_size*2)
        raw=render(lib,p,*data[1:4],o.canvas_size*2)
        mask=(idx>=0)&selected[idx]
        raw[mask,:3]=np.clip(.24*raw[mask,:3]+[15,181,149],0,255)
        tile=Image.fromarray(raw)
        tile=tile.crop(tile.getbbox())
        tile.thumbnail((216,261),Image.Resampling.LANCZOS)
        x=24+d%8*240
        y=137+d//8*303
        pen.rounded_rectangle((x,y,x+228,y+290),radius=12,fill=PANEL)
        sheet.paste(tile,(x+114-tile.width//2,y+24+(261-tile.height)//2),tile)
        pen.text((x+10,y+6),f"D{d:02}",font=font(18,True),fill=SOFT)
    sheet.save(OUT/"mask-cameras.png",compress_level=3)


if __name__=="__main__":
    show()
    gallery()
