"""Identify extra contact checks required beyond a signed four-sample Blender audit."""
import argparse
import csv
import json
import os
import re
import numpy as np
import torch

from night_worker import save,sha,throttle
from refine_contact import detect
from refine_contours import Kernels,gpu
from refine_fit import Skin
from refine_polish import load_surface,validate_parent
from refine_source import ROOT,PixelCentre,discover,ASSETS,output_folder
from refine_subframe import subposes
from refine_suite import verified


def pending(review):
    if review.get("pending") or not review.get("variants"):raise ValueError("Incomplete review")
    for name,versions in review["variants"].items():
        row=versions[-1]
        if row["name"]!=name or row.get("regressions"):raise ValueError("Unknown selection")
        dense=row.get("dense")
        if (row["peak_pairs"] or row["topology"].get("rest_crossing_pairs")!=0
                or (dense and (dense["peak"] or dense["substeps"]>=16))):
            continue
        yield name,row["version"]


def measure(k,mesh,skin):
    """Stream the interpolated transforms, keeping at most 24 poses resident on the GPU."""
    r,p=subposes(skin,16)
    faces=gpu(mesh.faces,torch.int32)
    ids=gpu(skin.ids,torch.long)
    local=gpu(mesh.vertices)[:,None]-gpu(skin.joints)[ids]
    values=gpu(skin.weights)
    counts=[]
    for a in range(0,len(p),24):
        rotation,origin=gpu(r[a:a+24]),gpu(p[a:a+24])
        points=torch.zeros((len(rotation),len(ids),3),device="cuda")
        for i in range(4):
            j=ids[:,i]
            point=(rotation[:,j]@local[None,:,i,:,None])[...,0]+origin[:,j]
            points+=point*values[None,:,i,None]
        hit=detect(k,points,faces).cpu().numpy()
        counts.extend(np.bincount(hit[:,0],minlength=len(points)).tolist())
    return counts


def summarize(name,version,digest,counts):
    if (not counts or len(counts)%16 or any(type(c)!=int or c<0 for c in counts)):
        raise ValueError("Expected 16 nonnegative pair counts per phase")
    return dict(name=name,version=version,hash=digest,steps=16,total=sum(counts),
                hits=sum(v>0 for v in counts),peak=max(counts),counts=counts)


def screen(key):
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,40}",key):raise ValueError("Invalid snapshot")
    folder=ROOT/"experiments"
    src=folder/("review_"+key+".json")
    review=json.loads(src.read_bytes())
    units=discover(ASSETS)
    results=[]
    k=Kernels()
    for name,version in pending(review):
        path=output_folder(version,name)
        if not verified(path):raise ValueError(f"Unverified model {path}")
        seq=PixelCentre(units[name])
        data=json.loads((path/"report.json").read_bytes())
        if json.loads(json.dumps(seq.manifest()))!=data["registration"]:raise ValueError("Source changed")
        mesh=load_surface(path,seq.orbit.meters_per_pixel)
        skin=Skin.load(path/"skin.npz")
        validate_parent(path,mesh,skin,seq.orbit.meters_per_pixel)
        row=summarize(name,version,data["hashes"]["walk.glb"],measure(k,mesh,skin))
        results.append(row)
        print(name,row["total"],row["hits"],flush=True)
        del mesh,skin,seq
    save(folder/f"screen_{key}.json",dict(review=key,review_hash=sha(src),models=results))
    path=folder/f"screen_{key}.csv"
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.writer(stream,delimiter=";")
        writer.writerow(["Модель","Версия","Отсчёты на RTX","С контактами","Пары","Пик","Пары на четвертях",
                         "Номера отсчётов от нуля","SHA-256 GLB"])
        for row in sorted(results,key=lambda a:-a["total"]):
            ids=" ".join(str(i) for i,x in enumerate(row["counts"]) if x)
            writer.writerow([row["name"],row["version"],len(row["counts"]),row["hits"],row["total"],
                             row["peak"],sum(row["counts"][::4]),ids,row["hash"]])
    print("Inspect in Blender:",*(r["version"]+"/"+r["name"] for r in results if r["total"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--review",required=True)
    args=parser.parse_args()
    device=os.environ.get("CUDA_VISIBLE_DEVICES")
    throttle(2)
    if device is None:os.environ.pop("CUDA_VISIBLE_DEVICES",None)
    else:os.environ["CUDA_VISIBLE_DEVICES"]=device
    torch.set_num_threads(1)
    screen(args.review)