"""Evaluate motion against the silhouette of the entire unit without inventing hidden labels."""
import argparse
import csv

import numpy as np

from night_hull import native,render
from night_worker import save,sha,throttle
from refine_action_review import ACTIONS,NAMES,UNITS,inputs
from refine_source import ROOT,output_folder


def excess(model,alpha):
    if model.shape!=alpha.shape or not model.any():raise ValueError("Invalid masks")
    return int(np.count_nonzero(model&~alpha)),int(model.sum())


def compare(folder,lib):
    record,(v,f,u,tex,tracks),images,basis,offset=inputs(folder)
    n=images["walk"].shape[-2]
    def mask(xyz,d):
        q=(xyz/record["scale"])@basis[d].T
        q[:,:2]-=offset[d]+.5
        if q[:,:2].min()<0 or q[:,:2].max()>n-1:raise ValueError(f"Clipped view {d}")
        return render(lib,q,f,u,tex,n)[:,:,3]>127
    base=[mask(v,d) for d in range(32)]
    result={}
    for key in ACTIONS:
        _,t,r=tracks[NAMES[key]]
        counts=np.empty((32,len(t)-1,4),int)
        for i in range(len(t)-1):
            xyz=v@r[i].T+t[i]
            for d in range(32):
                target=images[key][d,i,:,:,3]>127
                counts[d,i]=(*excess(base[d],target),*excess(mask(xyz,d),target))
        result[key]=counts
    return result


def summarize(group):
    a,b,c,d=group.reshape(-1,4).T
    return dict(frames=len(a),before=float((a/b).mean()),after=float((c/d).mean()),
                better=int((a*d>c*b).sum()),worse=int((a*d<c*b).sum()))


def audit(edition):
    lib=native(ROOT)
    base=output_folder(edition,"chariot").parent
    records={}
    rows=[]
    for name in UNITS:
        measurements=compare(base/name,lib)
        stats={}
        for key,counts in measurements.items():
            for d,p in np.ndindex(counts.shape[:2]):
                rows.append([name,key,d,p+1,int(d%4==2),*counts[d,p]])
            stats[key]=dict(all=summarize(counts),held=summarize(counts[2::4]))
        joined=np.concatenate(list(measurements.values()),axis=1)
        records[name]=dict(source=sha(base/name/"body.glb"),clips=stats,
                           all=summarize(joined),held=summarize(joined[2::4]))
        print(name,records[name]["all"],records[name]["held"],flush=True)
    file=base/"silhouette.csv"
    with file.open("x",encoding="utf-8-sig",newline="") as stream:
        writer=csv.writer(stream,delimiter=";")
        writer.writerow(["Модель","Действие","Ракурс","Фаза","Контрольный ракурс",
                         "На фоне до","Площадь до","На фоне после","Площадь после"])
        writer.writerows(rows)
    save(base/"silhouette.json",dict(files={file.name:sha(file)},units=records))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("edition")
    args=parser.parse_args()
    throttle(1)
    audit(args.edition)