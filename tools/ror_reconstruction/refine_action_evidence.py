"""Compile evidence shared by all actions. The score here compares two original sprites."""
from collections import Counter
import csv
import hashlib
import json

import numpy as np

from night_worker import sha
from refine_action_overlap import selection
from refine_source import ASSETS,discover,output_folder


def fingerprint(images):
    if len(images)!=32:raise ValueError("Missing images")
    return hashlib.sha256("|".join(images).encode("ascii")).hexdigest()


def validate(doc,rows):
    files=doc["files"]
    by_file={r["file"]:r for r in rows}
    if len(files)!=len(rows) or {r["file"] for r in files}!=set(by_file):raise ValueError("Changed source list")
    first={}
    counts=Counter()
    for j,item in enumerate(files):
        src=by_file[item["file"]]
        for k in ("sha256","action","ms","mode","state"):
            if src[k]!=item[k]:raise ValueError("Changed source record")
        mapping=np.asarray(item["mapping"])
        if (mapping.shape!=(32,len(item["phases"])) or mapping.dtype.kind not in "iu"
                or sorted([*mapping.ravel(),*item["omitted"]])!=list(range(src["count"]))
                or j and mapping.shape[1]!=src["frames"]):raise ValueError("Check aligned indices")
        for i,p in enumerate(item["phases"]):
            if (p["phase"]!=i+1 or fingerprint(p["images"])!=p["digest"]
                    or p["duplicate"]!=first.get(p["digest"]) or p["pixels"]<0):
                raise ValueError("Check pose registration")
            if j and not (1<=p["walk"]<=len(files[0]["phases"]) and 0<=p["training"]<=1 and
                    0<=p["held"]<=1 and 0<=p["outside"]<=p["pixels"]):
                raise ValueError("Check reference pose")
            first.setdefault(p["digest"],[item["file"],i+1])
            counts.update((d,key) for d,key in enumerate(p["images"]) if key!="empty")
    if len(counts)!=doc["unique"]:raise ValueError("Check distinct images")
    for item in files:
        for p in item["phases"]:
            if p["occurrences"]!=[counts[d,key] for d,key in enumerate(p["images"])]:
                raise ValueError("Check duplicate weight")
    return counts


def weights(item):
    """Use only on accepted frames. For a strict subset recount the subset first."""
    hits=np.asarray([p["occurrences"] for p in item["phases"]],np.float64).T
    return np.divide(1.,hits,out=np.zeros_like(hits),where=hits>0)


def summarize(doc,rows,writer):
    counts=validate(doc,rows)
    if abs(sum(weights(f).sum() for f in doc["files"])-len(counts))>.00001:
        raise ValueError("Not one vote per observed projection")
    seen=set()
    table=[]
    for j,f in enumerate(doc["files"]):
        fresh=empty=duplicate=0
        outside=pixels=0
        best=None
        unique=set()
        for p in f["phases"]:
            keys={(d,h) for d,h in enumerate(p["images"]) if h!="empty"}
            unique.update(keys)
            n=len(keys-seen)
            seen.update(keys)
            fresh+=n
            empty+=32-len(keys)
            duplicate+=int(p["duplicate"] is not None)
            pixels+=p["pixels"]
            if j:
                outside+=p["outside"]
                if best is None or p["training"]>best["training"]:best=p
            writer.writerow([doc["name"],f["file"],f["action"],p["phase"],p.get("walk",""),
                p.get("training",""),p.get("held",""),p.get("pixels"),p.get("outside",""),
                n,len(keys),*(p["duplicate"] or ["",""]),p["digest"]])
        row=dict(action=f["action"],file=f["file"],ms=f["ms"],count=len(f["phases"]),
                 omitted=len(f["omitted"]),fresh=fresh,empty=empty,unique=len(unique),repeats=duplicate,
                 pixels=pixels,outside=outside if j else None)
        if best:
            for k in ("training","held","phase","walk"):row[k]=best[k]
        table.append(row)
    return dict(records=table,unique=len(seen))


def collect_evidence(catalog,source,folder,models):
    units=discover(ASSETS)
    source_hash,rows=selection(catalog,units)
    if set(rows)!=set(models):raise ValueError("Incomplete inventory")
    path=folder/"evidence"
    path.mkdir(exist_ok=True,parents=True)
    file=path/"phases.csv"
    result={}
    with file.open("x",encoding="utf-8-sig",newline="") as stream:
        writer=csv.writer(stream,delimiter=";")
        writer.writerow(["Юнит","SLP","Действие","Фаза","Похожая фаза перемещения","IoU на 24 камерах",
                         "IoU на 8 контрольных камерах","Площадь","Вне масок перемещения",
                         "Впервые встречены","Непустые проекции","Повтор файла","Повтор фазы","SHA-256 позы"])
        for n in sorted(rows):
            p=output_folder(source,n)/"sources.json"
            doc=json.loads(p.read_bytes())
            if (doc["name"]!=n or doc["catalog"]!=source_hash or
                    doc["files"][0]["file"]!=units[n].sheet.name or
                    len(doc["files"][0]["phases"])*32!=models[n]["frames"]):
                raise ValueError("Check source assignment")
            for r in rows[n]:
                if sha(units[n].sheet.parent/r["file"])!=r["sha256"]:raise ValueError("Changed SLP file")
            result[n]=summarize(doc,rows[n],writer)
            result[n]["digest"]=sha(p)
    return dict(catalog=source_hash,version=source,files={file.name:sha(file)},units=result)