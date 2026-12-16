"""Publish the offline action study and compare all source identities before packaging."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np

from night_worker import sha,throttle
from refine_action_export import NAMES
from refine_action_fusion import read
from refine_action_review import ACTIONS,UNITS,VIEWS
from refine_source import output_folder


def package(edition,catalog,output=None):
    original=output_folder(edition,"chariot").parent
    movie=read(original/"actions.json")
    dest=original
    if output is not None:
        dest=output_folder(output,"chariot").parent
        dest.mkdir(exist_ok=False)
        for f in ["actions.json",*movie["files"],"silhouette.json","silhouette.csv"]:
            shutil.copyfile(original/f,dest/f)
        for name in UNITS:
            (dest/name).mkdir()
            record=read(original/name/"body.json")
            for f in ["body.json","blender.json",*record["files"]]:
                shutil.copyfile(original/name/f,dest/name/f)
        edition=output
    shape=read(dest/"silhouette.json")
    if shape["files"]["silhouette.csv"]!=sha(dest/"silhouette.csv"):
        raise ValueError("Check silhouette measurements")
    if (movie["stream"]["nb_read_frames"]!="1440" or
            any(sha(dest/f)!=h for f,h in movie["files"].items())):
        raise ValueError("Check movie frames")
    if [(c["clip"],c["view"],c["start"]) for c in movie["chapters"]]!=[
            (key,d,(i*4+j)*3) for i,d in enumerate(VIEWS) for j,key in enumerate(ACTIONS)]:
        raise ValueError("Video navigation mismatch")
    files=["actions.json",*movie["files"],"index.html","METHOD.md","measurements.csv"]
    files.extend(["silhouette.csv","silhouette.json"])
    index=output_folder(catalog,"actions")
    for f in ("catalog.csv","catalog.json"):
        shutil.copyfile(index/f,dest/f)
        files.append(f)
    approved=read(dest/"catalog.json")["files"]
    info=[]
    fusion=[]
    coverage=[]
    rows=[]
    for name,title in UNITS.items():
        src=dest/name
        record=read(src/"body.json")
        sources=read(src/"sources.json")
        pose=read(src/"registration.json")
        paint=read(src/"fusion.json")
        report=read(src/"coverage.json")
        proof=read(src/"blender.json")
        if (movie["checks"][name]!=sha(src/"body.json") or any(sha(src/f)!=h for f,h in record["files"].items())
                or report["source"]!=sha(src/"fusion.json") or pose["sources"]!=sha(src/"sources.json")
                or paint["registration"]!=sha(src/"registration.json")
                or len(sources["files"]["decay"]["duplicates"])!=32
                or not all(item["sheet"] in approved for item in sources["files"].values())):
            raise ValueError("Inconsistent action sources")
        result=shape["units"][name]
        if (result["source"]!=sha(src/"body.glb") or result["all"]["frames"]!=4608
                or result["held"]["frames"]!=1152):
            raise ValueError("Inconsistent silhouette data")
        rec={}
        for key in ACTIONS:
            a=pose["actions"][key]
            clip=record["motion"][key]
            check=proof[NAMES[key]]
            if (clip["frames"]!=a["accepted"] or check["keys"]!=1+a["accepted"]
                    or check["error"]>.00002 or len(a["rows"])!=45):
                raise ValueError("Animation check failed")
            r=a["diagnostic"]
            outline=result["clips"][key]["held"]
            if outline["frames"]!=8*a["accepted"]:raise ValueError("Missing validation cameras")
            rec[key]=dict(before=r[1],after=r[4],count=a["accepted"],ms=clip["period_ms"],outline=outline)
            for p,x in enumerate(a["rows"]):
                rows.append([name,key,p+1,int(p<a["accepted"]),clip["period_ms"],x[7],x[10],x[11],x[14],*x[:6]])
        info.append(dict(name=name,label=title,actions=rec,overall=result["held"]))
        files.extend(name+"/"+f for f in ["body.json","blender.json",*record["files"]])
        numbers=[f"{np.mean(paint[k]):.3f}".replace(".",",") for k in ("old","walk","multi")]
        pick="Четыре действия" if paint["applied"] else "Исходная"
        fusion.append([title,*numbers,pick])
        coverage.append([title,*[report["all"][k] for k in ("rays","texels","unseen","confirmed")]])
    with (dest/"measurements.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.writer(stream,delimiter=";")
        writer.writerow(["Модель","Действие","Фаза","В GLB","Шаг, мс","Ошибка до","Ошибка после",
                         "Доля совпадений, проверка","Доля совпадений, подбор","X","Y","Z","Rx × 65","Ry × 65","Rz × 65"])
        writer.writerows(rows)
    def table(records):
        return "".join("<tr>"+"".join(f"<td>{value}</td>" for value in row)+"</tr>" for row in records)
    template=Path(__file__).with_name("action_review.html").read_text(encoding="utf-8")
    page=template.replace("%%FUSION%%",table(fusion)).replace("%%COVERAGE%%",table(coverage))
    page=page.replace("%%CHAPTERS%%",json.dumps(movie["chapters"]))
    page=page.replace("%%RECORDS%%",json.dumps(info,ensure_ascii=False))
    if "%%" in page:raise ValueError("Missing HTML values")
    (dest/"index.html").write_text(page,encoding="utf-8")
    shutil.copyfile(Path(__file__).with_name("ACTIONS.md"),dest/"METHOD.md")
    target=dest.parent/("chariots_"+edition+".zip")
    tmp=target.with_suffix(".build.zip")
    if target.exists() or len(set(files))!=len(files):raise FileExistsError(target)
    with zipfile.ZipFile(tmp,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        for f in files:z.write(dest/f,f)
    with zipfile.ZipFile(tmp) as z:
        if set(z.namelist())!=set(files) or any(sha256(z.read(f)).hexdigest()!=sha(dest/f) for f in files):
            raise ValueError("Archive content mismatch")
    tmp.rename(target)
    print("Published",target,len(files),len(rows),target.stat().st_size,sha(target),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("edition")
    parser.add_argument("catalog")
    parser.add_argument("--output")
    args=parser.parse_args()
    throttle(1)
    package(args.edition,args.catalog,args.output)