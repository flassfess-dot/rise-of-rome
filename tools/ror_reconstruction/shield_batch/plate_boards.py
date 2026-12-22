"""Visual proof of separation, including a view of the arm with the shield hidden."""
from refine_shield_inspect import tile
from plate_movie import NAMES,render
import numpy as np
from plate_solid import settings
from watchmesh import ROOT,native,ROOT5,face_pass,visible
from night_review import font,playback
from refine_source import discover,ASSETS,PixelCentre
from PIL import Image,ImageDraw
from refine_pilot_review import GREEN,SOFT,DARK,TXT,PANEL

def boards():
    lib=native(ROOT)
    db=discover(ASSETS)
    sheet=Image.new('RGB',(1490,1724),DARK)
    pen=ImageDraw.Draw(sheet)
    pen.text((20,16),'Как устроено крепление щита',font=font(32,True),fill=TXT)
    pen.text((1470,22),'Экспорт GLB    /    Фаза 11',font=font(23),fill=GREEN,anchor='ra')
    labels=['До правки','После правки','Щит скрыт','Щит снаружи','Обратная сторона']
    for i,label in enumerate(labels):
        pen.text((161+i*292,74),label,font=font(22,True),anchor='ma',fill=GREEN if i in (1,4) else TXT)
    for k,n in enumerate(NAMES):
        a=settings(n)
        d=a.dest
        old,new=playback(a.path),playback(d/'walk.glb')
        mask=np.arange(len(new[1]))>=int(np.load(d/'parts.npz')['plate_start'])
        p=np.load(d/'posed.npz')
        c=p['centres'][10,3]
        hip=.57*c+.43*p['centres'][10,0]
        rot=p['rots'][10,3]@a.r
        front=rot.T*[ [1],[-1],[1] ]
        back=rot.T*[ [-1],[-1],[-1] ]
        view={'slinger':21,'heavy_cavalry':19}.get(n,18)
        o=PixelCentre(db[n]).orbit
        y=105+k*322
        pen.text((20,y),NAMES[n],font=font(19,True),fill=SOFT)
        size={'hoplite':1.26,'phalanx':1.2,'slinger':.845,'heavy_cavalry':1.22}.get(n,1.05)
        for i,(m,b,ctr,w,sel) in enumerate([(old,o.basis(view,18),hip,size,None),
                      (new,o.basis(view,18),hip,size,None),
                      (new,o.basis(14,15),hip,size,~mask),
                      (new,front,c,2.24*max(a.h,a.w),mask),
                      (new,back,c,2.24*max(a.h,a.w),mask)]):
            x=20+i*292
            pen.rounded_rectangle((x,y+28,x+281,y+309),9,PANEL)
            part=tile(lib,m,b,ctr,w,sel,i<3).resize((280,280),Image.Resampling.LANCZOS)
            sheet.paste(part,(x+1,y+29),part)
        gallery(n,o,old)
    sheet.save(ROOT5/'inspection.png',compress_level=3)

def gallery(n,o,data):
    """Expose the actual selected projection before rim extension, not a synthetic mask."""
    OUT=settings(n).dest
    lib=native(ROOT)

    selected=np.load(OUT/"chosen.npz")["tracked"]
    buffers=face_pass(data[1])
    sheet=Image.new("RGB",(1960,1360),DARK)
    pen=ImageDraw.Draw(sheet)
    pen.text((30,22),"Маска движения    /    "+NAMES[n],fill=TXT,font=font(37,True))
    pen.text((1930,28),"P3-SAM   /   32 ракурса   /   Фаза 11",fill=GREEN,font=font(29),anchor="ra")
    pen.text((30,81),"Бирюзовым выделены видимые грани прежней модели, по которым измерялось движение щита.",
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
