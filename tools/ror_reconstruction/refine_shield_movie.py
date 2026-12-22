"""Synchronized original sprite, approved mesh and reimported corrected mesh."""
import json
import subprocess
import numpy as np
from night_review import playback
from night_worker import sha
from night_hull import native
from refine_fabric_review import window,project,layout,page,FULL
from refine_highlights import encoder_environment
from refine_shield_fit import OUT,SOURCE,ROOT,ASSETS,PixelCentre,discover


def focus(seq,d):
    centre=np.array([.146,-.142,1.127])
    x,y=seq.orbit.basis(d,30)[:2]@centre/seq.orbit.meters_per_pixel+seq.orbit.anchor
    return round(x-45),round(y-57),90,114


def encode(dest,views,seq,lib,pair):
    temp=OUT/(dest+".pending.mp4")
    cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080",
         "-r","15","-i","-","-an","-filter_threads","1","-vf","fps=30","-c:v","h264_nvenc",
         "-g","30","-forced-idr","1","-force_key_frames","expr:gte(t,n_forced*1.0)",
         "-preset","p4","-tune","hq","-rc","vbr","-cq","13","-b:v","0","-pix_fmt","yuv420p",
         "-movflags","+faststart",str(temp)]
    chapters=[]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,env=encoder_environment()) as stream:
        for i,(d,detail) in enumerate(views):
            pts=tuple(project(m,seq,30,d) for m in pair)
            crop=focus(seq,d) if detail else window("longsword",pts,False)
            template=layout("Мечник с длинным мечом",d,detail,False,"Щит и левая рука")
            chapters.append(dict(view=d,start=i*2,close=detail,crop=list(map(int,crop))))
            for t in range(seq.period):
                frame=page(template,t,seq.period,crop,seq.frame(d,t),lib,pts,pair)
                if dest=="compare" and t==10:
                    frame.save(OUT/f"D{d:02}.png",compress_level=2)
                stream.stdin.write(frame.tobytes())
            print(dest,d,flush=True)
        stream.stdin.close()
        if stream.wait():raise ValueError("Encoding failed")
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-threads","1","-count_frames",
        "-select_streams","v:0","-show_entries","stream=width,height,duration,nb_read_frames,avg_frame_rate",
        "-of","json",str(temp)]))["streams"][0]
    if (int(info["nb_read_frames"])!=len(views)*FULL or abs(float(info["duration"])-len(views)*2)>.0001 or
        info["width"]!=1920 or info["height"]!=1080 or info["avg_frame_rate"]!="30/1"):
        raise ValueError(info)
    target=OUT/(dest+".mp4")
    temp.replace(target)
    return dict(video=target.name,sha=sha(target),info=info,chapters=chapters)


def movie():
    seq=PixelCentre(discover(ASSETS)["longsword"])
    pair=playback(SOURCE),playback(OUT/"walk.glb")
    if seq.period*2!=FULL or len(pair[0][0])!=len(pair[1][0]) or len(pair[1][0])!=seq.period:
        raise ValueError("Changed timeline")
    lib=native(ROOT)
    featured=[(10,False),(15,True),(16,True),(17,True),(19,True),(21,True),(24,False),(1,True),(8,False)]
    a=encode("compare",featured,seq,lib,pair)
    b=encode("all32",[(d,False) for d in range(32)],seq,lib,pair)
    meta=dict(original=sha(SOURCE),corrected=sha(OUT/"walk.glb"),phases=seq.period,files=[a,b])
    (OUT/"videos.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")


if __name__=="__main__":
    movie()
