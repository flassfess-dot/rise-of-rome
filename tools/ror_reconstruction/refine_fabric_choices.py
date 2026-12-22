"""Recheck the remaining noisy clips with less sharpening, then freeze texture choices."""
import argparse
import gc
import shutil
import time

import numpy as np
from PIL import Image
import torch

from night_worker import save,sha
from refine_action_bundle import checked
from refine_cart_views import light
from refine_contours import gpu
from refine_fabric import load,inventory,entries
from refine_source import ASSETS,discover,output_folder
from refine_texture_detail import solve,evidence,quality,observe,acceptable


def revisit(rec):
    r=rec["after"]
    # No extra sharpening on already stable surfaces or custom cloth atlases.
    return not rec["protected"] and (r["jumps"]>.069 or r["still"]>5.2)


def options(image,rays,links):
    old=gpu(image)
    edge,density=evidence(len(image),rays,links)
    trust=(density*2.7).clamp(0,1)
    for spacing in (3.45,2.65):
        field,mid=solve(image,rays,spacing)
        for label,sharp in (("soft",.02+.22*edge),("clear",.045+.47*edge)):
            value=old+(field+sharp*mid-old)*trust
            yield label+str(round(spacing*100)),value.round().clamp(0,255)


def refine(n,row,db,rec):
    glb,seq,angle,data=load(n,row,db)
    if sha(glb)!=rec["source"] or sha(seq.unit.sheet)!=rec["sheet"]:raise ValueError("Check reference")
    rays,links=observe(seq,angle,data)
    baseline=rec["before"]
    current=rec["after"]
    tests={}
    selection=None
    for label,tex in options(data[3],rays,links):
        m=quality(tex,rays,links)
        tests[label]=m
        if not acceptable(baseline,m):continue
        if (m["jumps"]<current["jumps"]*.92 and m["still"]<current["still"]
                and m["noise"]<=current["noise"] and m["motion"]<=current["motion"]+.05
                and m["edge_mae"]<=current["edge_mae"]+.42):
            selection=(label,m,tex.byte().cpu().numpy())
            break
    return selection,tests


def screen(src,dest,rows,only=None):
    light()
    db=discover(ASSETS)
    for n in only or sorted(rows):
        origin=output_folder(src,n)
        folder=output_folder(dest,n)
        if not (origin/"detail.json").exists():continue
        old=checked(origin,"detail.json")
        key=sha(origin/"detail.json")
        if old["source"]!=rows[n]["source"]:raise ValueError("Source mismatch")
        if (folder/"detail.json").exists():
            if checked(folder,"detail.json")["initial"]!=key:raise ValueError("Changed first pass")
            continue
        folder.mkdir(exist_ok=True,parents=True)
        started=time.monotonic()
        result=dict(old,initial=key,first=old["selection"])
        changed=None
        if revisit(old):
            changed,tests=refine(n,rows[n],db,old)
            result["options"].update(tests)
        if changed is None:
            for file in old["files"]:shutil.copyfile(origin/file,folder/file)
        else:
            label,values,pix=changed
            file=folder/"base.png"
            Image.fromarray(pix).save(file,compress_level=2)
            result.update(selection=label,after=values,files={file.name:sha(file)})
        result["review_seconds"]=round(time.monotonic()-started,2)
        save(folder/"detail.json",result)
        print(n,old["selection"],result["selection"],round(old["after"]["jumps"],4),
              round(result["after"]["jumps"],4),flush=True)
        gc.collect()
        torch.cuda.empty_cache()


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("baskets")
    cli.add_argument("first")
    cli.add_argument("final")
    cli.add_argument("models",nargs="*")
    args=cli.parse_args()
    screen(args.first,args.final,entries(args.baskets),args.models)