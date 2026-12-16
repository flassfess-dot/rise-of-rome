"""Compare registered driver crops and score the same exposed lines in two exports."""
import argparse
import json
import subprocess

import numpy as np
from PIL import Image,ImageDraw

from night_hull import native,render
from night_review import font,playback
from night_worker import save,sha,throttle
from refine_source import ASSETS,ROOT,PixelCentre,discover,output_folder
from refine_suite import verified
from refine_thin import evaluate
from refine_trace_mesh import trace_record


def compare(src,folder,output,measure=True,coach=False):
    prev,record,lines=trace_record(folder)
    if not verified(src):raise ValueError("Check the updated model")
    info=json.loads((src/"standing.json").read_bytes())
    trace=info["trace"]
    if coach:
        finish=info["finish"]
        prev=output_folder(finish["version"],src.name)
        if not verified(prev) or sha(prev/"walk.glb")!=finish["source"]:raise ValueError("Check body reference")
    if any(trace[k]!=value for k,value in record.items()):raise ValueError("Wrong baseline")
    dest=output
    dest.mkdir(parents=True,exist_ok=True)
    lib=native(ROOT)
    before=playback(prev/"walk.glb")
    after=playback(src/"walk.glb")
    seq=PixelCentre(discover(ASSETS)[src.name])
    sources=[sha(path/"walk.glb") for path in (prev,src)]
    stats=dest/"comparison.json"
    if measure:
        track=lines[:,:6].reshape(-1,2,3)
        a,b=evaluate(lib,seq,track,prev,src)
        if a["pixels"]!=b["pixels"]:raise ValueError("Different sets of reference pixels")
        save(stats,dict(before=a,after=b,sources=sources))
    if json.loads(stats.read_bytes())["sources"]!=sources:raise ValueError("Wrong scores")

    half=134 if coach else 89
    height=124+4*half
    def panel(track,d,p,center):
        o=seq.orbit
        if track is None:
            x,y=center
            return seq.frame(d,p).crop((x-118,y-half,x+118,y+half)).resize((472,4*half),Image.Resampling.NEAREST)
        xyz,f,uv,rgb,_=track
        pts=xyz[p]/o.meters_per_pixel@o.basis(d,30).T
        pts[:,:2]=(pts[:,:2]+o.anchor-center+[118.5,half+.5])*3.-.5
        image=Image.fromarray(render(lib,np.ascontiguousarray(pts),f,uv,rgb,max(708,half*6)))
        return image.crop((0,0,708,half*6)).resize((472,4*half),Image.Resampling.LANCZOS)

    def render_row(d,p):
        base=Image.new("RGB",(1440,height),"#0d1926")
        pen=ImageDraw.Draw(base)
        title="Рама, кузов и колёса" if coach else "Колесница с лучником"
        pen.text((17,12),title,font=font(27,True),fill="#f3f5fb")
        pen.text((1418,15),f"D{d:02}    /    Фаза {p+1:02} из 45",font=font(20),fill="#b1c9df",anchor="ra")
        pen.line((16,56,1424,56),fill="#436075",width=1)
        focus=[0.,54.,88.] if coach else [0.,6.,154.]
        center=np.rint((np.array(focus)@seq.orbit.basis(d,30).T)[:2]+seq.orbit.anchor).astype(int)
        for i,(tag,src,ink) in enumerate([('Оригинал',None,'#f3f5fb'),('До правки',before,'#edc28a'),('После правки',after,'#7ae3c8')]):
            x=i*480+240
            pen.text((x,85),tag,font=font(23,True),fill=ink,anchor='mm')
            if i:pen.line((x-240,72,x-240,height-21),fill="#2c4556")
            tile=panel(src,d,p,center)
            base.paste(tile,(x-236,110),tile)
        return base
    target=dest/"detail.mp4"
    tmp=dest/"detail.build.mp4"
    if target.exists():raise FileExistsError(target)
    cmd=["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s",f"1440x{height}",
         "-r","15","-i","-","-an","-filter_threads","1","-vf","fps=30","-c:v","libx264",
         "-threads","2","-preset","veryfast","-crf","15","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    views=[0,16,24,8,4,20,12,28] if coach else [8,24,4,20,12,28,0,16]
    images={}
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as stream:
        for d in views:
            for p in range(seq.period):
                pic=render_row(d,p)
                if p==5:
                    path=dest/f"row{d}.png"
                    if path.exists():
                        if not np.array_equal(np.asarray(Image.open(path)),np.asarray(pic)):
                            raise ValueError("Replayed close-up changed")
                    else:pic.save(path)
                    images[path.name]=sha(path)
                stream.stdin.write(pic.tobytes())
            print("detail",d,flush=True)
        stream.stdin.close()
        if stream.wait():raise ValueError("Video encoding")
    count=int(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=nb_read_frames","-of","csv=p=0",str(tmp)],text=True))
    if count!=720:raise ValueError("Missing frames")
    tmp.replace(target)
    save(dest/"detail.json",dict(files={target.name:sha(target),stats.name:sha(stats),**images},
         frames=count,views=views,period=seq.period,sources=sources,focus="coach" if coach else "trace"))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("version")
    parser.add_argument("trace")
    parser.add_argument("output")
    parser.add_argument("--reuse-scores",action="store_true")
    parser.add_argument("--coach",action="store_true",help="Focus on the frame and compare with its direct predecessor")
    args=parser.parse_args()
    throttle(2)
    name="chariot_archer"
    compare(output_folder(args.version,name),output_folder(args.trace,name),
            output_folder(args.output,name),not args.reuse_scores,args.coach)