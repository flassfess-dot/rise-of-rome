"""Reproduce the accepted models with one camera per chapter and a complete orbit review."""
import argparse
import json
import subprocess
from pathlib import Path

from night_hull import native
from night_worker import save,sha,throttle
from refine_asset_diagnose import entries
from refine_asset_gallery import NAMES
from refine_highlights import encoder_environment
from refine_silhouette_review import movie,read
from refine_source import ASSETS,ROOT,discover,output_folder


def inputs(batch):
    base=output_folder(batch,"review").parent
    data=read(base.with_name(batch+"_batch.json"))
    table,rows=entries(batch)
    if sha(table)!=data["table"] or set(r[0] for r in rows)!=set(data["models"]):
        raise ValueError("Check batch snapshot")
    return data,rows


def verify(record,folder):
    info=read(folder/"review.json")
    frames=record["frames"]//32
    chapters=info["chapters"]
    first=chapters[0]
    worst=record["summary"]["after"]
    if (info["model"]!=record["checked"] or info["source"]!=record["version"]
        or worst["view"]!=first["view"] or first["poster_phase"]!=worst["phase"]
        or len(chapters)<8 or not {0,4,8,12,16,20,24,28}.issubset(c["view"] for c in chapters)
        or int(info["stream"]["nb_read_frames"])!=len(chapters)*frames*2
        or any(sha(folder/f)!=h for f,h in info["files"].items())):
        raise ValueError("Mismatched film "+folder.name)
    return info


def make(batch,before,output,names):
    data,_=inputs(batch)
    rows={r[0]:r for r in entries(before)[1]}
    units=discover(ASSETS)
    lib=native(ROOT)
    for name in names:
        rec=data["models"][name]
        dest=output_folder(output,name)
        if not dest.exists():
            movie(lib,rows[name],units[name],output_folder(rec["version"],name),dest)
        verify(rec,dest)
        print("verified",name,flush=True)


def combine(batch,output,*,sources=None):
    data,rows=inputs(batch)
    folder=output_folder(output,"review").parent
    dest=folder/"review.mp4"
    if dest.exists():raise FileExistsError(dest)
    tmp=folder/"review.build.mp4"
    chapters=[]
    starts=[]
    count=0
    for row in rows:
        name=row[0]
        record=data["models"][name]
        info=verify(record,folder/name)
        clip=info["chapters"][0]
        duration=record["frames"]//32/15.
        starts.append(str(count/30.))
        chapters.append(dict(name=name,title=NAMES[name],start=count/30.,duration=duration,
            view=clip["view"],phase=clip["poster_phase"],movie=info["files"]["walk.mp4"],
            poster=info["files"][f'D{clip["view"]:02}.png'],version=record["version"],
            index=info["chapters"],summary=record["summary"]))
        if "phase_update" in record:
            update=record["phase_update"]
            if info["reference"]!=update["previous"]:raise ValueError("Wrong video baseline")
            chapters[-1].update(phase_update=update)
        if "incremental" in record:
            short=folder/"evidence"/(name+".mp4")
            if not short.is_file():raise ValueError("Missing incremental comparison")
            chapters[-1].update(incremental=record["incremental"],incremental_sha=sha(short))
        count+=int(duration*30)
    cmd=["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080",
         "-r","30","-i","-","-an","-c:v","h264_nvenc","-forced-idr","1",
         "-force_key_frames",",".join(starts),"-preset","p4","-tune","hq",
         "-rc","vbr","-cq","13","-b:v","0","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,env=encoder_environment()) as stream:
        for c in chapters:
            frames=round(c["duration"]*30)
            source=folder/c["name"]/"walk.mp4"
            # Limit frame count explicitly. A B-frame can have DTS < duration and PTS >= duration.
            decode=["ffmpeg","-v","error","-threads","2","-i",str(source),"-an","-frames:v",str(frames),
                    "-filter_threads","1","-pix_fmt","rgb24","-f","rawvideo","-"]
            with subprocess.Popen(decode,stdout=subprocess.PIPE) as pipe:
                for i in range(frames):
                    block=pipe.stdout.read(1920*1080*3)
                    if len(block)!=1920*1080*3:raise ValueError("Truncated "+str(source))
                    stream.stdin.write(block)
                if pipe.stdout.read(1) or pipe.wait():raise ValueError("Decode failed")
        stream.stdin.close()
        if stream.wait():raise ValueError("Encoding failed")
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=width,height,duration,nb_read_frames,avg_frame_rate","-of","json",str(tmp)]))["streams"][0]
    if (int(info["nb_read_frames"])!=count or abs(float(info["duration"])-count/30)>.0001 or info["width"]!=1920
            or info["height"]!=1080 or info["avg_frame_rate"]!="30/1"):raise ValueError(info)
    tmp.rename(dest)
    meta=dict(batch=batch,summary=data["summary"],chapters=chapters,stream=info,video=sha(dest),archive=data["archive"])
    if sources:meta["evidence"]=sources
    extra=folder/"evidence/motion.json"
    if extra.exists():
        motion=read(extra)
        if (motion["model"]!=data["models"]["chariot_archer"]["digest"]
                or any(sha(extra.parent/f)!=v for f,v in motion["files"].items())):
            raise ValueError("Check driver evidence")
        meta.update(motion=motion["model"])
    save(folder/"review.json",meta)
    publish(folder,meta)
    print("verified",len(rows),info,flush=True)


def publish(folder,meta):
    template=Path(__file__).with_name("silhouette_review.html").read_text("utf-8")
    page=template.replace("__RECORDS__",json.dumps(meta,ensure_ascii=False).replace("</","<\\/"))
    (folder/"index.html").write_text(page,"utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("batch")
    parser.add_argument("output")
    parser.add_argument("names",nargs="*")
    parser.add_argument("--before")
    parser.add_argument("--combine",action="store_true")
    args=parser.parse_args()
    throttle(2)
    if args.combine:
        if args.names or args.before:parser.error("Use --combine by itself")
        combine(args.batch,args.output)
    else:
        if not args.before or not args.names:parser.error("Specify the source table and the units")
        make(args.batch,args.before,args.output,args.names)