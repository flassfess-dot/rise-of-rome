"""Publish the validated driver refinement alongside the unchanged, checked models."""
import argparse
import os
import shutil
import numpy as np
from night_worker import sha,throttle,save
from refine_asset_diagnose import entries
from refine_silhouette_gallery import inputs,make,verify,combine
from refine_silhouette_publish import check,read,publish
from refine_source import ASSETS,discover,output_folder

NAME="chariot_archer"


def folder(label):
    return output_folder(label,NAME).parent


def checked(base,leaf):
    data=read(base/leaf)
    if any(sha(base/f)!=v for f,v in data["files"].items()):
        raise ValueError(f"Stale {leaf}")
    return data


def admit(args):
    previous,_=inputs(args.previous)
    reference=previous["models"][NAME]
    old=output_folder(reference["version"],NAME)
    new=output_folder(args.model,NAME)
    colour=output_folder(args.colour,NAME)
    proof=checked(colour,"report.json")
    if proof["sources"]!=[sha(f/"walk.glb") for f in (old,new)]:raise ValueError("Check paired colour")
    measurements=proof["measurements"]
    for k in ("upper","driver"):
        report=measurements[k]
        if (report["after"]>=report["before"] or report["weighted"][1]>=report["weighted"][0]):
            raise ValueError(f"Colour regression in {k}")
    with np.load(colour/"paired.npz") as pack:
        pair=pack["complete"]
        for i,path in enumerate((old,new)):
            values=np.asarray(read(path/"scores.json")["values"])[:,:,1]
            if not np.array_equal(pair[:,:,i],values):raise ValueError("Unreproducible metrics")
        delta=pair[:,:,1]-pair[:,:,0]
        if np.any(delta[:,:,0]<0.) or delta[:,:,0].mean()<=0 or delta[:,:,2].mean()>=0.:
            raise ValueError("Check silhouettes and RGB")
    table,rows=entries(args.baseline)
    if previous["source"]!=sha(table):raise ValueError("Changed baseline")
    units=discover(ASSETS)
    data={}
    for row in rows:
        key=row[0]
        ref=previous["models"][key]
        if key==NAME:
            record=check(row,units[key],new,[args.fit])
            if not record["status"]=="accepted":raise ValueError("Unverified replacement")
            data[key]=record
        else:
            record=check(row,units[key],output_folder(ref["version"],key),[ref["fit"]])
            if record!=ref:raise ValueError("Unrelated change "+key)
            data[key]=ref
    if not folder(args.batch).with_name(args.batch+"_batch.json").exists():
        publish(table,rows,data,args.batch)
    actual,_=inputs(args.batch)
    if (actual["models"]!=data or actual["archive"]!=sha(folder(args.batch).with_name(args.batch+"_models.zip"))):
        raise ValueError("Check new inventory")
    print("verified",actual["summary"],flush=True)


def link(source,dest):
    if not dest.exists():
        try:os.link(source,dest)
        except OSError:shutil.copyfile(source,dest)
    if sha(source)!=sha(dest):raise ValueError("Changed reused file")


def gallery(args):
    old=folder(args.previous_view)
    base=folder(args.out)
    data,_=inputs(args.batch)
    film=output_folder(args.driver,NAME)
    detail=checked(film,"review.json")
    motion=folder(args.timeline)
    checked(motion,"summary.json")
    if (detail["after"]!=data["models"][NAME]["digest"] or detail["summary"]["scores"][3]>=detail["summary"]["scores"][2]):
        raise ValueError("Check measured motion")
    base.mkdir(exist_ok=True,parents=True)
    evidence=base/"evidence"
    evidence.mkdir(exist_ok=True)
    for src in (old/"evidence/profiles.png",motion/"confidence.png",motion/"confidence.csv",
                film/"driver.mp4",output_folder(args.colour,NAME)/"compare.csv"):
        link(src,evidence/src.name)
    save(evidence/"motion.json",dict(files={f.name:sha(f) for f in evidence.iterdir() if f.name!="motion.json"},
                                      model=detail["after"],summary=detail["summary"]))
    for name,item in data["models"].items():
        if name==NAME:continue
        review=verify(item,old/name)
        dest=base/name
        dest.mkdir(exist_ok=True)
        for f in ["review.json",*review["files"]]:link(old/name/f,dest/f)
    make(args.batch,args.before,args.out,[NAME])
    combine(args.batch,args.out)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("step",choices=("models","gallery"))
    for name in ("baseline","previous","model","fit","colour","batch"):parser.add_argument(name)
    for name in ("previous_view","driver","timeline","out","before"):parser.add_argument(name,nargs="?")
    args=parser.parse_args()
    throttle(2)
    if args.step=="models":
        admit(args)
    else:
        if not args.before:parser.error("Missing gallery paths")
        gallery(args)