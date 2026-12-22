"""Screen the complete movement inventory for grain, flicker and lost detail."""
import argparse
import gc
import time
import traceback

from PIL import Image
import torch

from refine_carried import SUPPORTED
from refine_texture_detail import acceptable,observe,quality,variants
import numpy as np
from night_review import playback
from night_worker import save,sha
from refine_action_bundle import checked
from refine_actor_stage import Stage
from refine_cart_views import light
from refine_pilot_mesh import PILOTS
from refine_source import output_folder,discover,ASSETS,PixelCentre

CART={"chariot":"withers_v1353","chariot_archer":"withers_v1353","scythed_chariot":"harness_v1311"}


def inventory(version="census_v1495"):
    rows=checked(output_folder(version,"review"),"scores.json")["models"]
    if set(rows)!=set(discover(ASSETS)):raise ValueError("Check movement inventory")
    return rows


def load(n,row,db):
    src=output_folder(row["version"],n)
    glb=src/("assembly.glb" if n in CART else "walk.glb")
    if row["source"]!=sha(glb):raise ValueError("Changed source "+n)
    angle=PILOTS[n][2] if n in PILOTS else 30
    if n in CART:
        stage=Stage(output_folder(CART[n],n),src)
        seq=stage.seq
        data=(stage.positions[:,stage.ids]*seq.orbit.meters_per_pixel,
              stage.tri[7],stage.uv,stage.occupied,None)
    else:
        seq=PixelCentre(db[n])
        data=playback(glb)
    if row["count"]!=seq.period*32 or len(data[0])!=seq.period:raise ValueError("Check animation")
    return glb,seq,angle,data


def fit(n,row,db,dest):
    begun=time.monotonic()
    glb,seq,angle,data=load(n,row,db)
    rgb=data[3]
    rays,links=observe(seq,angle,data)
    before=quality(rgb,rays,links)
    options={}
    selection="original"
    after=before
    dest.mkdir(parents=True,exist_ok=True)
    file=dest/"base.png"
    protected=n in SUPPORTED or n=="priest"
    if not protected:
        for label,tex in variants(rgb,rays,links):
            test=quality(tex,rays,links)
            options[label]=test
            if acceptable(before,test):
                selection=label
                after=test
                Image.fromarray(tex.byte().cpu().numpy()).save(file,compress_level=2)
                break
    seconds=round(time.monotonic()-begun,2)
    result=dict(name=n,source=sha(glb),version=row["version"],file=glb.name,angle=angle,
        sheet=sha(seq.unit.sheet),total=32*seq.period,side=len(rgb),seconds=seconds,protected=protected,
        before=before,after=after,options=options,selection=selection,
        files={} if selection=="original" else {file.name:sha(file)})
    save(dest/"detail.json",result)
    print(n,selection,seconds,len(rays),*[tuple(round(m[x],4) for x in ("mae","still","jumps","contrast"))
            for m in (before,after)],flush=True)


def entries(baskets):
    rows=inventory()
    for n in SUPPORTED:
        root=output_folder(baskets,n)
        result=checked(root,"result.json")
        if result["source"]!=rows[n]["source"]:raise ValueError("Check prior basket "+n)
        rows[n].update(version=baskets,source=sha(root/"walk.glb"))
    return rows


def batch(dest,names,baskets):
    light()
    rows=entries(baskets) if baskets else inventory()
    db=discover(ASSETS)
    failed=[]
    for n in names or sorted(rows):
        if not baskets and n in SUPPORTED:continue
        output=output_folder(dest,n)
        if (output/"detail.json").exists():
            if checked(output,"detail.json")["source"]!=rows[n]["source"]:raise ValueError("Stale audit")
            continue
        try:fit(n,rows[n],db,output)
        except Exception:
            failed.append(n)
            traceback.print_exc()
        gc.collect()
        torch.cuda.empty_cache()
    if failed:raise ValueError(failed)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dest")
    cli.add_argument("models",nargs="*")
    cli.add_argument("--baskets")
    args=cli.parse_args()
    batch(args.dest,args.models,args.baskets)