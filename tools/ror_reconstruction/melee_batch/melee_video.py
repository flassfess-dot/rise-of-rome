"""Synchronized comparison rendered directly from both GLB files and the registered walk."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from melee_io import names,source,geom,combine,load_views,dest,ROOT
from night_review import font,playback
from night_worker import sha
from night_hull import render,native
from refine_highlights import encoder_environment
import json,subprocess

NAMES={'chariot':'Колесница','scythed_chariot':'Серпоносная колесница'}
TITLES={'full':'Общий вид','hand':'Хват и двустороннее копьё','deck':'Короб и настил',
        'wheel':'Ступица и обод','blades':'Серпы и ступица','tack':'Крепление упряжи',
        'front':'Нагрудник и сбруя','legs':'Ход задних ног','driver':'Возница',
        'single':'Конь отдельно','left':'Левый конь отдельно','right':'Правый конь отдельно',
        'box':'Ходовая часть отдельно','worst':'Самое слабое совпадение силуэта','diff':'Наибольшая потеря силуэта'}
ACC='#6ee0c3'
FG='#f1f4fa'
SUB='#b6c8d6'
W,H=1280,720
CENTER=[222,640,1058]

def layout(n,d,close):
    pic=Image.new("RGB",(W,H),'#0c1722')
    pen=ImageDraw.Draw(pic)
    pen.text((23,13),NAMES[n],font=font(30,True),fill=FG)
    pen.text((1257,20),f"{TITLES[close]}    /    D{d:02}",font=font(20,True),fill=ACC,anchor="ra")
    for x,label,col in zip(CENTER,['Оригинал','До правки','После правки'],[FG,FG,ACC]):
        pen.rounded_rectangle((x-204,108,x+204,668),11,'#233447')
        pen.text((x,71),label,font=font(22,True),anchor="ma",fill=col)
    pen.text((1257,682),'В центре и справа показана одна часть сборки' if close in ('left','right','single','box') else 'Цикл в замедлении',font=font(18),fill=SUB,anchor='ra')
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


def window(focus,b,sc,anchor,ref,trajectories):
    if focus not in ('full','worst','diff'):
        c,span,aspect={
          'hand':([-.22,.84,2.14],1.28,1.05),'wheel':([.775,.85,.56],1.55,1.03),
          'blades':([1.13,.85,.56],1.54,1.12),'deck':([0,.66,.85],1.76,1.21),
          'driver':([0,.54,1.57],1.91,1.22),'tack':([0,-1.34,1.20],2.20,.95),
          'front':([.45,-1.73,1.15],1.73,1.02),'legs':([0,-.335,.65],2.25,1.04),
          'single':([0,-1.12,.87],3.44,.95),'left':([.524,-1.1,.87],3.43,.95),
          'right':([-.524,-1.1,.87],3.43,.95),'box':([0,-.10,.76],3.90,.85)
        }[focus]
        centre=np.array(c)@b[:2].T/sc+anchor
        width=round(span/sc);height=round(width*aspect)
        return *np.rint(centre-[width/2,height/2]).astype(int),width,height
    y,x=np.nonzero(ref[:,:,:,3].max(0)>0)
    lo=np.floor(np.min([[x.min(),y.min()]]+[t[:,:,:2].min((0,1)) for t in trajectories],axis=0)).astype(int)
    hi=np.ceil(np.max([[x.max(),y.max()]]+[t[:,:,:2].max((0,1)) for t in trajectories],axis=0)).astype(int)
    return *list(lo-4),*list(hi-lo+9)

def video(n,all_views=False,stage='final'):
    folder=dest/n
    d=folder/stage
    data=load_views(n)
    reference=np.load(folder/'sprites.npy',mmap_mode='r')
    bs,sc,anchor=data['basis'],data['scale'],data['anchor']
    quality=json.loads((d/'quality.json').read_text())
    if sha(d/'assembly.glb')!=quality['target'] or sha(source(n))!=quality['source']:
        raise ValueError('Stale metrics')
    w,k0=quality['worst_change']
    u,t0=quality['worst']
    if all_views:
        stem='all32'
        views=[(i,'full') for i in range(32)]
    else:
        stem='compare'
        views=[(16,'full'),(12,'full'),(19,'driver'),(16,'hand'),(24,'deck'),(17,'wheel'),
               (23,'blades' if n==names[1] else 'box'),(8,'tack'),(15,'front'),(19,'legs')]
        views+=([(0,'left'),(16,'right'),(20,'box')] if n==names[1] else [(0,'single')])
        views.extend([(0,'full'),(24,'full'),(w,'diff'),(u,'worst')])
    scenes=[geom(source(n)),geom(d/'assembly.glb')]
    assembly=tuple(combine(s.items) for s in scenes)
    pair=assembly
    lib=native(ROOT)
    count=reference.shape[1]
    if count!=45 or any(len(m[0])!=count for m in pair):raise ValueError('Timing mismatch')
    chapters=[]
    with output(d,stem) as stream:
        for i,(view,detail) in enumerate(views):
            b=bs[view]
            if detail in ('left','right','single','box'):
                def subset(s):
                    if detail=='box':return [k for k,o in s.items.items() if o.skin==1]
                    return [dict(left='Horse.L',right='Horse.R',single='Horse')[detail]]
                pair=tuple(combine(s.items,subset(s)) for s in scenes)
            else:pair=assembly
            pts=[]
            for model in pair:
                p=model[0]@b.T/sc
                p[:,:,:2]+=anchor
                pts.append(p)
            arr=reference[view]
            l,t,width,height=window(detail,b,sc,anchor,arr,pts)
            chapters.append(dict(view=int(view),detail=detail,second=i*2,crop=list(map(int,[l,t,width,height]))))
            r=min(395/width,546/height)
            size=round(width*r),round(height*r)
            scale=1.45*r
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
                focus=t0 if detail=='worst' else k0 if detail=='diff' else 10
                if not all_views and k in [(focus+delta)%45 for delta in ((-1,0,1) if detail in ('diff','worst') else (0,))]:
                    frame.save(d/f'{detail}_D{view:02}_P{k+1:02}.png',compress_level=2)
                repeats=(k+1)*60//count-k*60//count
                stream.stdin.write(frame.tobytes()*repeats)
            if (i+1)%4==0:print(n,stem,i+1,flush=True)
        stream.stdin.close()
        if stream.wait():raise ValueError('FFmpeg failed')
    info=check(d,stem,chapters)
    info.update(source=quality['source'],candidate=quality['target'])
    (d/(stem+'.json')).write_text(json.dumps(info,indent=2))
    print(n,stem,'OK',info['info']['duration'],flush=True)


def overview(stage='final'):
    parts=[];chapters=[]
    for n in names:
        d=dest/n/stage
        parts.append(f"file '{n}/{stage}/compare.mp4'")
        meta=json.loads((d/'compare.json').read_text())
        if meta['candidate']!=sha(d/'assembly.glb') or meta['sha']!=sha(d/'compare.mp4'):
            raise ValueError('Out of date video')
        start=2*len(chapters)
        for c in meta['chapters']:chapters.append(dict(c,unit=n,second=start+c['second']))
    p=dest/'chapters.txt'
    p.write_text('\n'.join(parts)+'\n')
    subprocess.run(['ffmpeg','-v','error','-y','-f','concat','-safe','1','-i',p.name,'-c','copy',
                    '-movflags','+faststart','compare.pending.mp4'],cwd=dest,check=True)
    (dest/'compare.json').write_text(json.dumps(check(dest,'compare',chapters),indent=2))

def run(stage='final',full=False):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as pool:list(pool.map(lambda n:video(n,full,stage),names))
    if not full:overview(stage)
