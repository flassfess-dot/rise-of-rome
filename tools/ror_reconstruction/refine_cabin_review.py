"""Direct comparisons, visible anatomy and an independently hidden occupant."""
import json
import subprocess
import numpy as np
from PIL import Image,ImageDraw

from night_hull import render,native
from night_review import font,playback
from night_worker import sha,save
from refine_highlights import encoder_environment
from refine_source import ROOT,discover,ASSETS,PixelCentre


def projection(angle,elevation):
    t,h=np.deg2rad([angle,elevation])
    side=np.array([np.sin(t),-np.cos(t),0])
    eye=np.array([-np.cos(t)*np.cos(h),-np.sin(t)*np.cos(h),np.sin(h)])
    return np.stack([side,np.cross(side,eye),eye])


def clip_section(points,coords,faces,body,mask,distance):
    """Clip the near cabin wall against one plane, keeping the complete driver."""
    heights=distance[faces]
    count=(heights<=0.).sum(1)
    out=[faces[mask&(body|(count==3))]]
    xyz=[points]
    uv=[coords]
    start=len(points)
    for n in (1,2):
        f=faces[mask&~body&(count==n)]
        if not len(f):continue
        odd=((distance[f]<=0.)==(n==1)).argmax(1)
        a,b,c=np.take_along_axis(f,(odd[:,None]+np.arange(3))%3,axis=1).T
        u,w=np.arange(start,start+len(f)),np.arange(start+len(f),start+2*len(f))
        for end in (b,c):
            t=(distance[a]/(distance[a]-distance[end]))[:,None]
            xyz.append(points[a]+t*(points[end]-points[a]))
            uv.append(coords[a]+t*(coords[end]-coords[a]))
        out.append(np.column_stack([a,u,w]) if n==1 else np.column_stack([u,b,c]))
        if n==2:out.append(np.column_stack([u,c,w]))
        start+=len(f)*2
    return np.vstack(xyz),np.ascontiguousarray(np.vstack(out),np.int32),np.ascontiguousarray(np.vstack(uv),np.float32)


def panels(lib,seq,previous,after,roles,d,p,labels=None,name='chariot_archer'):
    o=seq.orbit
    scale=o.meters_per_pixel
    basis=o.basis(d,30)
    def pose(data):
        pts,f,uv,rgb,_=data
        xyz=(pts[p]/scale)@basis.T
        xyz[:,:2]+=o.anchor
        return Image.fromarray(render(lib,xyz,f,uv,rgb,o.canvas_size))
    source=seq.frame(d,p)
    pivot=[0,37,133] if name=="chariot_archer" else [0,56,138]
    origin=np.rint((np.array(pivot)@basis.T)[:2]+o.anchor).astype(int)
    left,top=origin-[124,94]
    frame=(left,top,left+248,top+188)
    images=[r.crop(frame).resize((404,306),Image.Resampling.LANCZOS)
            for r in [source,pose(previous),pose(after)]]
    pts,f,uv,rgb,_=after
    xyz=pts[p]/scale
    driver=(roles==1)
    actor=driver[f[:,0]]
    def detail(degrees,altitude,center,zoom,mask):
        q=(xyz-center)@projection(degrees,altitude).T*zoom+[220,220,0]
        im=render(lib,q,np.ascontiguousarray(f[mask],dtype=np.int32),uv,rgb,440)
        return Image.fromarray(im).crop((0,47,440,393))
    if labels is not None:
        full=detail(d*11.25,7,[-4,17 if name=="chariot_archer" else 45,140],1.62,actor)
        base=np.isin(labels,["Body","Rail","Deck","Frame","Hitch","Upright","Trim","Brace"])
        cart=detail(260+.40*((d*11.25+180)%360-180),33,[0,pivot[1]+6,79],2.20,base[f[:,0]])
        # Move the actual parts apart along Z only in the explanatory view.
        xyz=xyz.copy()
        xyz[labels=="Body",2]+=41.
        xyz[np.isin(labels,["Rail","Upright","Trim","Brace"]),2]+=48.
        xyz[np.isin(labels,["Frame","Hitch"]),2]-=36.
        xyz[labels=="Deck",2]+=3.
        separated=detail(306+.27*((d*11.25+180)%360-180),19,[0,pivot[1]+5,89],1.72,base[f[:,0]])
        return images+[full,cart,separated]
    full=detail(d*11.25,10,[-4,27,135],1.90,actor)
    # Reveal the floor and walls with a higher rear camera.
    az=245+0.29*((d*11.25+180)%360-180)
    deck=detail(az,46,[0,46,87],1.65,~actor)
    # A true section. Remove only nearer faces of the surrounding model.
    az=0. if d in [0,4,24,28] else 180.
    view=projection(az,5.)
    mid=np.array([-5.,34.,130.])
    keep=(xyz[f,1].max(1)>-47)|actor
    # Shade the section in two flat material colours, hiding textural confusion.
    q=(xyz-mid)@view.T*1.79+[220,220,0]
    a,b,c=np.moveaxis(q[f],1,0)
    normal=np.cross(c-a,b-a)
    vertex=np.zeros_like(q)
    for ids in f.T:np.add.at(vertex,ids,normal)
    light=(vertex@[-.43,-.68,.64])/np.maximum(1.e-6,np.linalg.norm(vertex,axis=1))
    value=.39+.60*light.clip(0.,1.)
    code=np.ascontiguousarray(np.column_stack([value,.14+.72*driver]),np.float32)
    palette=np.where(np.arange(256)[:,None,None]<128,[103,164,203],[245,192,109])
    palette=(palette*np.linspace(.05,1.,256)[None,:,None]).round().astype(np.uint8)
    q,section,code=clip_section(q,code,f,actor,keep,(xyz-mid)@view[2]-2.)
    profile=Image.fromarray(render(lib,q,section,code,palette,440)).crop((0,47,440,393))
    images.extend([full,profile,deck])
    return images


def frame(images,d,p,coach=False,name="chariot_archer"):
    out=Image.new("RGB",(1440,870),"#0d1620")
    pen=ImageDraw.Draw(out)
    heading={"chariot_archer":"Колесница с лучником","chariot":"Обычная колесница","scythed_chariot":"Серпоносная колесница"}[name]
    pen.text((28,16),heading,font=font(29,True),fill="#f3f6fa")
    pen.text((1412,24),f"D{d:02}    /    Фаза {p+1:02} из 45    /    15 фаз в секунду",font=font(20),fill="#b1c9df",anchor="ra")
    pen.line((28,59,1412,59),fill="#3e556b")
    pen.line((28,414,1412,414),fill="#3e556b")
    labels=["Оригинал","До разделения","После разделения","Возница отдельно","Боковой срез кузова","Без возницы"]
    if coach:
        labels=["Оригинал","Прежняя модель","Новая сборка","Возница отдельно","Пустой кузов","Короб, пол и рама"]
    for i,im in enumerate(images):
        x=240+480*(i%3)
        y=105 if i<3 else 462
        color=["#f1f5f8","#f4bf80","#79e7c2","#79e7c2","#c4d6e5","#c4d6e5"][i]
        pen.text((x,y-22),labels[i],fill=color,font=font(22,True),anchor="mm")
        if i%3:pen.line((x-240,y-32,x-240,y+im.height),fill="#2b4053")
        out.paste(im,(x-im.width//2,y),im)
    pen.line((28,818,1412,818),fill="#3e556b")
    caption=("Справа внизу части раздвинуты для осмотра. В сборке ноги опираются на пол, короб и рама движутся вместе." if coach else
             "На срезе возница выделен золотым, кузов — голубым. Ноги и пол восстановлены по пропорциям.")
    pen.text((28,843),caption,font=font(19),fill="#c7d7e5",anchor="lm")
    return out


def draw(src,prior,dest,preview=False):
    lib=native(ROOT)
    seq=PixelCentre(discover(ASSETS)[src.name])
    before=playback(prior/"walk.glb")
    now=playback(src/"walk.glb")
    with np.load(dest/"groups.npz") as pack:role=pack["group"][pack["weld"]]
    report=json.loads((dest/"parts.json").read_bytes())
    if report["source"]!=sha(src/"walk.glb") or report["output"]!=sha(dest/"assembly.glb"):
        raise ValueError("Wrong instances")
    with np.load(src/"standing.npz") as pack, np.load(dest/"groups.npz") as ids:
        labels=pack["roles"][ids["weld"]] if "roles" in pack else None
    def picture(d,p):return frame(panels(lib,seq,before,now,role,d,p,labels,src.name),d,p,labels is not None,src.name)
    if preview:
        for d in (0,8,16,24,12):picture(d,5).save(dest/f"draft{d}.png")
        return
    encode(dest,picture,[sha(prior/"walk.glb"),report["source"],report["output"]])


def encode(dest,picture,sources):
    directions=[0,16,24,8,4,20,12,28]
    tmp=dest/"compare.build.mp4"
    out=dest/"compare.mp4"
    cmd=["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1440x870",
         "-r","15","-i","-","-an","-filter_threads","1","-vf","fps=30","-c:v","h264_nvenc",
         "-preset","p4","-tune","hq","-rc","vbr","-cq","15","-b:v","0","-pix_fmt","yuv420p",
         "-movflags","+faststart",str(tmp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,env=encoder_environment()) as stream:
        for d in directions:
            for p in range(45):
                pic=picture(d,p)
                if p==5:pic.save(dest/f"D{d:02}.png")
                stream.stdin.write(pic.tobytes())
            print("angle",d,flush=True)
        stream.stdin.close()
        if stream.wait():raise ValueError("Video encoding")
    count=int(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=nb_read_frames","-of","csv=p=0",str(tmp)],text=True))
    if count!=720:raise ValueError("Missing frames")
    tmp.replace(out)
    save(dest/"compare.json",dict(views=directions,period=45,frames=count,fps=30,sha256=sha(out),
        sources=sources))
    print(out,count,flush=True)