"""Synchronized comparison rendered directly from both GLB files and the registered walk."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from plate_solid import SHAPES,settings
from watchmesh import ROOT,ROOT5
from night_review import font,playback
from night_worker import sha
from night_hull import render,native
from refine_highlights import encoder_environment
import json,subprocess

NAMES={"broadsword":"Мечник с широким мечом","hoplite":"Гоплит","phalanx":"Фаланга",
       "slinger":"Пращник","heavy_cavalry":"Тяжёлая кавалерия"}
HINT={"broadsword":"Бронзовый щит","hoplite":"Овальный щит","phalanx":"Изогнутый щит",
      "slinger":"Щит на предплечье","heavy_cavalry":"Щит над шеей коня"}
ACC='#6ee0c3'
FG='#f1f4fa'
SUB='#b6c8d6'
W,H=1280,720
CENTER=[222,640,1058]

def layout(n,d,close):
    pic=Image.new("RGB",(W,H),'#0c1722')
    pen=ImageDraw.Draw(pic)
    pen.text((23,13),NAMES[n],font=font(30,True),fill=FG)
    pen.text((1257,20),f"{HINT[n]}    /    D{d:02}",font=font(20,True),fill=ACC,anchor="ra")
    for x,label,col in zip(CENTER,['Оригинал','До правки','После правки'],[FG,FG,ACC]):
        pen.rounded_rectangle((x-204,108,x+204,668),11,'#233447')
        pen.text((x,71),label,font=font(22,True),anchor="ma",fill=col)
    pen.text((1257,682),'Крупный план' if close else 'Весь силуэт',font=font(18),fill=SUB,anchor='ra')
    return pic

def output(folder,stem):
    target=folder/(stem+'.pending.mp4')
    cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
         '-r','30','-i','-','-an','-filter_threads','1','-c:v','h264_nvenc','-g','60',
         '-forced-idr','1','-force_key_frames','expr:gte(t,n_forced*2.0)',
         '-preset','p4','-tune','hq','-rc','vbr','-cq','15','-b:v','0','-pix_fmt','yuv420p',
         '-movflags','+faststart',str(target)]
    return subprocess.Popen(cmd,stdin=subprocess.PIPE,env=encoder_environment())

def check(folder,stem,chapters):
    temp=folder/(stem+'.pending.mp4')
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-threads','1','-count_frames',
        '-select_streams','v:0','-show_entries','stream=width,height,duration,nb_read_frames,avg_frame_rate',
        '-of','json',str(temp)]))['streams'][0]
    if (int(info['nb_read_frames'])!=len(chapters)*60 or abs(float(info['duration'])-len(chapters)*2)>.0001 or
        info['width']!=W or info['height']!=H or info['avg_frame_rate']!='30/1'):
        raise ValueError(info)
    target=folder/(stem+'.mp4')
    temp.replace(target)
    return dict(video=target.name,sha=sha(target),info=info,chapters=chapters)

def frame_window(cfg,focus,b,sc,anchor,ref,trajectories):
    if focus:
        span={'hoplite':1.34,'phalanx':1.35,'slinger':.99,'heavy_cavalry':1.45,'broadsword':1.10}[cfg.name]
        shift=.37 if cfg.name!='slinger' else .25
        point=(1-shift)*cfg.c+shift*cfg.S
        centre=point@b[:2].T/sc+anchor
        width=round(span/sc)
        height=round(width*1.35)
        return *np.rint(centre-[width/2,height/2]).astype(int),width,height
    y,x=np.nonzero(ref[:,:,:,3].max(0)>0)
    lo=np.floor(np.min([[x.min(),y.min()]]+[t[:,:,:2].min((0,1)) for t in trajectories],axis=0)).astype(int)
    hi=np.ceil(np.max([[x.max(),y.max()]]+[t[:,:,:2].max((0,1)) for t in trajectories],axis=0)).astype(int)
    return *list(lo-4),*list(hi-lo+9)

def video(n,all_views=False):
    a=settings(n)
    d=a.dest
    data=np.load(d/'observed.npz')
    reference=data['ref']
    bs,sc,anchor=data['basis'],data['scale'],data['anchor']
    quality=json.loads((d/'quality.json').read_text())
    if sha(d/'walk.glb')!=quality['target'] or sha(a.path)!=quality['source']:
        raise ValueError('Stale metrics')
    w,k0=quality['worst_change']
    u,t0=quality['worst']
    if all_views:
        stem='all32'
        views=[(i,False) for i in range(32)]
    else:
        stem='compare'
        views=[(10,False),(15,True),(18,True),(21,True)]
        for view in (w,(w+1)%32,(w-1)%32,(w+2)%32,1,16):
            if (view,True) not in views:views.append((view,True))
            if len(views)==6:break
        views.append((u,False))
    pair=playback(a.path),playback(d/'walk.glb')
    lib=native(ROOT)
    count=reference.shape[1]
    if count>60 or any(len(m[0])!=count for m in pair):raise ValueError('Timing mismatch')
    chapters=[]
    with output(d,stem) as stream:
        for i,(view,detail) in enumerate(views):
            b=bs[view]
            pts=[]
            for model in pair:
                p=model[0]@b.T/sc
                p[:,:,:2]+=anchor
                pts.append(p)
            arr=reference[view]
            l,t,width,height=frame_window(a,detail,b,sc,anchor,arr,pts)
            chapters.append(dict(view=int(view),detail=detail,second=i*2,crop=list(map(int,[l,t,width,height]))))
            r=min(395/width,546/height)
            size=round(width*r),round(height*r)
            scale=1.35*r
            dw,dh=round(width*scale),round(height*scale)
            template=layout(n,view,detail)
            for p in pts:
                p[:,:,:2]=(p[:,:,:2]-[l,t]+.5)*scale-.5
            for k,raw in enumerate(arr):
                frame=template.copy()
                pen=ImageDraw.Draw(frame)
                pen.line((22,56,1258,56),'#31465b',3)
                pen.line((22,56,22+round(1236*(k+1)/count),56),ACC,3)
                pen.text((23,682),f'Фаза {k+1:02} из {count}',font=font(18),fill=SUB)
                layers=[Image.fromarray(raw).crop((l,t,l+width,t+height))]
                for m,p in zip(pair,pts):
                    layer=render(lib,p[k],*m[1:4],max(dw,dh))
                    layers.append(Image.fromarray(layer[:dh,:dw]))
                for x,tile in zip(CENTER,layers):
                    tile=tile.resize(size,Image.Resampling.BICUBIC)
                    frame.paste(tile,(x-size[0]//2,388-size[1]//2),tile)
                if not all_views and ((view,k,detail)==(w,k0,True) or (view,k,detail)==(u,t0,False) or (view,k,detail)==(18,10,True)):
                    frame.save(d/f'D{view:02}_P{k+1:02}.png',compress_level=2)
                repeats=(k+1)*60//count-k*60//count
                stream.stdin.write(frame.tobytes()*repeats)
            if (i+1)%4==0:print(n,stem,i+1,flush=True)
        stream.stdin.close()
        if stream.wait():raise ValueError('FFmpeg failed')
    info=check(d,stem,chapters)
    info.update(source=quality['source'],candidate=quality['target'])
    (d/(stem+'.json')).write_text(json.dumps(info,indent=2))
    print(n,stem,'OK',info['info']['duration'],flush=True)

def combine():
    parts=[]
    chapters=[]
    for n in NAMES:
        d=ROOT5/n
        parts.append(f"file '{n}/compare.mp4'")
        meta=json.loads((d/'compare.json').read_text())
        if meta['candidate']!=sha(d/'walk.glb') or meta['sha']!=sha(d/'compare.mp4'):
            raise ValueError('Out of date video')
        start=2*len(chapters)
        for c in meta['chapters']:chapters.append(dict(c,unit=n,second=start+c['second']))
    p=ROOT5/'chapters.txt'
    p.write_text('\n'.join(parts)+'\n')
    subprocess.run(['ffmpeg','-v','error','-y','-f','concat','-safe','1','-i',p.name,'-c','copy',
                    '-movflags','+faststart','compare.pending.mp4'],cwd=ROOT5,check=True)
    (ROOT5/'compare.json').write_text(json.dumps(check(ROOT5,'compare',chapters),indent=2))

def run(names=SHAPES,full=False):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as pool:list(pool.map(lambda n:video(n,full),names))
