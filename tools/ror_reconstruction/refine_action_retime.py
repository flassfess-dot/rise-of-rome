"""Audit an existing review against the original clock and rebuild only mistimed clips."""
import argparse
import csv
from hashlib import sha256
import io
import re
from zipfile import ZipFile,ZIP_DEFLATED

import numpy as np

from audit_export import validate
from night_review import playback
from night_worker import save,sha,throttle,VALIDATOR
from refine_source import ROOT,ASSETS,discover,output_folder
from rig_gltf import read_glb,save_glb,accessor


def times(tree,data):
    anim,=tree["animations"]
    refs={sampler["input"] for sampler in anim["samplers"]}
    return {i:accessor(tree,data,i).ravel() for i in refs}


def overwrite(tree,data,seconds):
    clip,=tree["animations"]
    if seconds<=0 or not np.isfinite(seconds):raise ValueError("Check clock")
    if any(s.get("interpolation","LINEAR")!="LINEAR" for s in clip["samplers"]):
        raise ValueError("Only linear interpolation is supported")
    for idx,t in times(tree,data).items():
        entry=tree["accessors"][idx]
        if (len(t)<2 or t[0]!=0 or not np.all(np.diff(t)>0)
                or sum(a["bufferView"]==entry["bufferView"] for a in tree["accessors"])!=1
                or any(s["output"]==idx for s in clip["samplers"])):
            raise ValueError("Ambiguous timeline")
        old=t.astype(float)
        step=old[-1]/(len(t)-1)
        if np.max(abs(old-np.arange(len(t))*step))>1.e-6:raise ValueError("Non-uniform key spacing")
        t[:]=np.arange(len(t),dtype=np.float32)*np.float32(seconds/(len(t)-1))
        entry["min"]=[float(t[0])]
        entry["max"]=[float(t[-1])]


def fix(src,dest,seconds):
    tree,buf=read_glb(src)
    data=bytearray(buf)
    overwrite(tree,data,seconds)
    save_glb(tree,data,dest)
    issues=validate(dest,VALIDATOR,dest.with_suffix(".validation.json"))
    if issues["numErrors"] or issues["numWarnings"]:raise ValueError("Invalid animation")
    a,b=read_glb(src)
    c,e=read_glb(dest)
    for i in range(len(a["accessors"])):
        old,new=accessor(a,b,i),accessor(c,e,i)
        if i in times(a,b):
            if (abs(new[-1,0]-seconds)>1.e-6 or
                    np.max(np.abs(new/new[-1]-old/old[-1]))>2.e-7):raise ValueError("Key order changed")
        elif not np.array_equal(old,new):raise ValueError("Modified non-time accessor")
    if not all(np.array_equal(before,after) for before,after in zip(playback(src)[:4],playback(dest)[:4])):
        raise ValueError("Changed pose, geometry or atlas")


def publish(edition,output):
    if any(not re.fullmatch("[a-z0-9_]+",s) for s in (edition,output)):raise ValueError("Check edition")
    base=ROOT/"experiments"
    archive=base/(output+"_models.zip")
    table=base/(output+"_status.csv")
    if archive.exists() or table.exists() or (base/output).exists():raise FileExistsError(output)
    old=base/(edition+"_status.csv")
    header,*rows=csv.reader(old.read_text("utf-8-sig").splitlines(),delimiter=";")
    units=discover(ASSETS)
    audit={}
    tmp=archive.with_suffix(".build.zip")
    with ZipFile(tmp,"x",compression=ZIP_DEFLATED,compresslevel=2) as z:
        for row in rows:
            name=row[0]
            filename="assembly.glb" if "chariot" in name else "walk.glb"
            src=output_folder(row[1],name)/filename
            if sha(src)!=row[-1] or int(row[3])%32:raise ValueError("Changed input")
            track=times(*read_glb(src))
            seconds=int(row[3])//32*units[name].ms/1000.
            before=[float(t[-1]) for t in track.values()]
            changed=max(abs(value-seconds) for value in before)>1.e-6
            audit[name]=dict(source=row[-1],original=before,target=seconds,changed=changed)
            if changed:
                dest=output_folder(output,name)/filename
                dest.parent.mkdir(parents=True)
                fix(src,dest,seconds)
                row[1],row[-1]=output,sha(dest)
                print(name,before,seconds,flush=True)
                src=dest
            audit[name]["result"]=row[-1]
            z.write(src,"models/"+name+".glb")
        stream=io.StringIO()
        csv.writer(stream,delimiter=";").writerows([header,*rows])
        summary=stream.getvalue().encode("utf-8-sig")
        z.writestr("review.csv",summary)
    with ZipFile(tmp) as z:
        if len(audit)!=len(rows) or len(z.namelist())!=len(rows)+1 or z.read("review.csv")!=summary:
            raise ValueError("Incomplete review")
        for name,meta in audit.items():
            if sha256(z.read("models/"+name+".glb")).hexdigest()!=meta["result"]:
                raise ValueError("Changed archive member")
    tmp.rename(archive)
    table.write_bytes(summary)
    save(base/(output+"_clock.json"),dict(source=sha(old),clock=sha(ASSETS.parent/"Data/empires.dat"),
                                          archive=sha(archive),models=audit))
    print(len(audit),archive,sha(archive),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("edition")
    parser.add_argument("output")
    args=parser.parse_args()
    throttle(1)
    publish(args.edition,args.output)