"""Pack a portable review of the final 45 movements and verify each chapter against its poster."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess

from PIL import Image
import numpy as np

from night_worker import save,sha,throttle
from refine_action_bundle import checked
from refine_carried import SUPPORTED
from refine_fabric import inventory
from refine_fabric_riders import RIDERS
from refine_source import output_folder


def label(n,detail):
    if n=="priest":return "Ткань рясы"
    if n in SUPPORTED:return "Корзина и текстура"
    if detail["selection"]=="original":return "Без изменений"
    if n in RIDERS:return "Текстура и цвет в движении"
    return "Текстура"


def record(n,source,paths,custom):
    detail,model,video=[output_folder(v,n) for v in paths]
    art=checked(detail,"detail.json")
    mesh=checked(model,"model.json")
    film=checked(video,"review.json")
    if (film["model"]!=sha(model/"model.json") or mesh["detail"]!=sha(detail/"detail.json")
            or art["source"]!=mesh["source"] or art["selection"]!=mesh["selection"]
            or source["count"]!=art["total"] or art["name"]!=n or mesh["name"]!=n):
        raise ValueError(f"Unmatched provenance for {n}")
    before=art["before"]
    reference=art["source"]
    if n in SUPPORTED or n=="priest":
        old=json.loads((output_folder(custom,n)/"prior.json").read_bytes())
        if old["sheet"]!=art["sheet"]:raise ValueError("Check prior sheet")
        before=old["values"]
        reference=old["source"]
    if reference!=film["reference"] or (n!="priest" and source["source"]!=reference):
        raise ValueError("Different GLB in comparison")
    after=art["after"]
    changed=mesh["files"][mesh["file"]]!=reference
    if changed!=(label(n,art)!="Без изменений"):raise ValueError("Check decision")
    if changed and (after["jumps"]>=before["jumps"] or after["still"]>=before["still"]):
        raise ValueError("Temporal regression")
    if not changed and before!=after:raise ValueError("Unexpected change to metrics")
    entry=dict(code=n,name=source["name"],status=label(n,art),total=art["total"],
               version=model.parent.name,source=reference,filename=mesh["file"],changed=changed,
               before=before,after=after,clips=film["chapters"],duration=float(film["stream"]["duration"]),
               sha=mesh["files"][mesh["file"]],movie_sha=film["files"]["compare.mp4"])
    if entry["duration"]!=len(film["chapters"])*2:raise ValueError("Wrong chapter timing")
    return entry,mesh["files"],film["files"]


def stage(n,row,root,paths,custom):
    detail,model,video=[output_folder(v,n) for v in paths]
    info,meshes,films=record(n,row,paths,custom)
    folder=root/"models"/n
    folder.mkdir(parents=True,exist_ok=True)
    for src,files in ((model,meshes),(video,films)):
        for f,h in files.items():
            dest=folder/f
            if not dest.exists():shutil.copyfile(src/f,dest)
            if sha(dest)!=h:raise ValueError("Check copied artifact "+n)
    at="models/"+n+"/"
    preview=next(c["poster"] for c in info["clips"] if c["detail"])
    info.update(model=at+info["filename"],video=at+"compare.mp4",poster=at+preview)
    return info


def mean(items):
    keys=("mae","still","jumps","contrast","edge_mae","noise","motion")
    return {phase:{k:sum(r[phase][k] for r in items)/len(items) for k in keys} for phase in ("before","after")}


def write_table(items,file):
    header=["Модель","Код","Решение","Проверено кадров","Скачки до, %","Скачки после, %",
            "Изменение цвета до","Изменение цвета после","Контраст к прежнему, %",
            "Ошибка RGB до","Ошибка RGB после","Ошибка границ до","Ошибка границ после",
            "Шум до","Шум после","Видео","GLB"]
    with file.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.writer(stream,delimiter=";")
        writer.writerow(header)
        for row in items:
            a,b=row["before"],row["after"]
            values=[a["jumps"]*100,b["jumps"]*100,a["still"],b["still"],100*b["contrast"]/a["contrast"],
                    a["mae"],b["mae"],a["edge_mae"],b["edge_mae"],a["noise"],b["noise"]]
            writer.writerow([row["name"],row["code"],row["status"],row["total"],
                *(f"{v:.4f}".replace(".",",") for v in values),row["video"],row["model"]])
    with file.open(encoding="utf-8-sig",newline="") as stream:
        rows=list(csv.reader(stream,delimiter=";"))
    if len(rows)!=len(items)+1 or any(len(row)!=len(header) for row in rows):raise ValueError("Table mismatch")


def concatenate(root,items,name):
    manifest=root/(name+".txt")
    manifest.write_text("".join(f"file '{item['video']}'\n" for item in items),encoding="ascii")
    target=root/(name+".mp4")
    chapters=[";FFMETADATA1"]
    count=0
    for item in items:
        end=count+int(item["duration"]*30)
        chapters.extend(["[CHAPTER]","TIMEBASE=1/30",f"START={count}",f"END={end}",f"title={item['name']}"])
        count=end
    metadata=root/(name+".ffmeta")
    metadata.write_text("\n".join(chapters)+"\n",encoding="utf-8")
    if not target.exists():
        subprocess.run(["ffmpeg","-v","error","-n","-f","concat","-safe","0","-i",manifest.name,
            "-i",metadata.name,"-map_metadata","1","-map_chapters","1","-map","0:v","-c","copy",
            "-movflags","+faststart",target.name],cwd=root,check=True)
    proof=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries",
        "stream=width,height,duration,nb_frames,avg_frame_rate:chapter=start_time,end_time:chapter_tags=title",
        "-of","json",str(target)]))
    stream=proof["streams"][0]
    if (int(stream["nb_frames"])!=count or stream["width"]!=1920 or stream["height"]!=1080
            or stream["avg_frame_rate"]!="30/1" or abs(float(stream["duration"])-count/30)>.001
            or len(proof["chapters"])!=len(items)):raise ValueError(proof)
    index=0
    for row,ch in zip(items,proof["chapters"],strict=True):
        if abs(index-float(ch["start_time"]))>.001 or ch["tags"]["title"]!=row["name"]:
            raise ValueError("Invalid movie index")
        index+=row["duration"]
    return dict(name=name,sha=sha(target),stream=stream,chapters=len(items))


def decoded(path,items):
    # Decode the entire movie. Compare every chapter's sampled pose with the
    # directly rendered PNG from the source clip at the exact same frame number.
    proof={}
    count=0
    for row in items:
        for chapter in row["clips"]:
            proof[count+chapter["poster_frame"]]=path.parent/"models"/row["code"]/chapter["poster"]
        count+=int(row["duration"]*30)
    cmd=["ffmpeg","-v","error","-xerror","-threads","2","-i",str(path),"-map","0:v:0","-filter_threads","1",
         "-vf","scale=320:180:flags=area","-pix_fmt","rgb24","-f","rawvideo","-"]
    diff=[]
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as stream:
        for t in range(count):
            frame=stream.stdout.read(320*180*3)
            if len(frame)!=320*180*3:raise ValueError("Incomplete decode")
            if t not in proof:continue
            shot=Image.open(proof[t]).convert("RGB").resize((320,180),Image.Resampling.BOX)
            error=abs(np.asarray(shot,dtype=float)-np.frombuffer(frame,dtype=np.uint8).reshape(180,320,3))
            if error.mean()>4.:raise ValueError(f"Check frame {t}, delta {error.mean()}")
            diff.append(float(error.mean()))
        if stream.stdout.read(1) or stream.wait():raise ValueError("Unexpected trailing frame")
    return dict(frames=count,posters=len(diff),max_error=max(diff))


def run(args):
    rows=inventory()
    out=output_folder(args.dest,"review")
    items=[]
    for n,entry in rows.items():
        labels=args.cavalry if n in RIDERS else args.models
        if n=='priest' and args.linen:labels=args.linen
        items.append(stage(n,entry,out,labels,args.previous))
    items.sort(key=lambda r:(not r["changed"],-r["before"]["jumps"],r["code"]))
    if len(items)!=45 or sum(r["total"] for r in items)!=56480:raise ValueError("Check inventory")
    updated=[r for r in items if r["changed"]]
    standard=[r for r in updated if r["code"] not in SUPPORTED and r["code"]!="priest"]
    summary=dict(changed=len(updated),unchanged=len(items)-len(updated),batch=len(standard),
                 standard=mean(standard),updated=mean(updated),all=mean(items))
    print("summary",summary,flush=True)
    write_table(items,out/"audit.csv")
    videos=[]
    for name,subset in (("baskets",[r for r in items if r["code"] in SUPPORTED]),("all",items)):
        report=concatenate(out,subset,name)
        report.update(decoded(out/(name+".mp4"),subset))
        print("checked",report,flush=True)
        videos.append(report)
    template=Path(__file__).with_name("fabric_review.html").read_text(encoding="utf-8")
    html=template.replace("__RECORDS__",json.dumps(items,ensure_ascii=False).replace("<","\\u003c"))
    if json.loads(html.split('id="dataset">')[1].split("</script>")[0])!=items:raise ValueError("Check embedded data")
    (out/"index.html").write_text(html,encoding="utf-8")
    save(out/"report.json",dict(summary=summary,movies=videos,rows=items,
        files={f:sha(out/f) for f in ("all.mp4","baskets.mp4","index.html","audit.csv")}))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dest")
    cli.add_argument("previous")
    cli.add_argument("--linen",nargs=3)
    cli.add_argument("--models",nargs=3,required=True)
    cli.add_argument("--cavalry",nargs=3,required=True)
    throttle(2)
    run(cli.parse_args())