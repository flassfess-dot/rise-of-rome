"""Publish synchronized comparisons, source cutouts and the eight-view motion check."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw

from night_review import font
from night_worker import save,sha
from refine_action_bundle import checked
from refine_chariot_page import link
from refine_silhouette_fit import read
from refine_source import output_folder
from refine_waist_movie import TITLES,UNITS,VIEWS


def photos(src,dest):
    evidence=read(src/"data.json")
    rows=[r for r in evidence["sheets"] if r["scale"]==4]
    frames={}
    for r in rows:
        path=src/r["crops"]
        if sha(path)!=r["sha256"]:raise ValueError("Check original sheet")
        frames[r["action"]]=np.load(path,mmap_mode="r")
    if len(frames)!=5:raise ValueError("Incomplete action set")
    if not np.array_equal(frames["death"][:,-1],frames["decay"][:,0]):
        raise ValueError("Unexpected final pose")
    out=[]
    for d in (24,21,0,16,27,8):
        item=Image.new("RGB",(7*290,340),"#243647")
        pen=ImageDraw.Draw(item)
        for i,(act,label,t) in enumerate((("walk","Ходьба",9),("idle","Ожидание",9),
                ("attack","Атака",20),("death","Падение",4),("decay","Финал",1),
                (None,"Падение",17),(None,"Падение",45))):
            if act:
                sub=Image.fromarray(frames[act][d,t-1]).resize((280,280),Image.Resampling.NEAREST)
            else:
                sub=Image.open(src/f"D{d:02}_{t:02}.png").convert("RGBA")
                sub.thumbnail((280,280),Image.Resampling.LANCZOS)
            x=i*290
            pen.rectangle((x+4,50,x+285,331),fill="#3e5466")
            pen.text((x+10,9),f"{label}  ·  {t:02}",font=font(24,True),fill=("#fac688" if not act else "#eff7ff"))
            item.paste(sub,(x+145-sub.width//2,190-sub.height//2),sub)
        key=src.name+f"_{d:02}.png"
        item.save(dest/key)
        out.append(dict(view=d,file=key))
    return out


def chapters(movie):
    info=checked(movie,"video.json")
    seq=info["chapters"]
    if ([c["view"] for c in seq if not c["parts"]]!=list(VIEWS)
            or [c["view"] for c in seq if c["parts"]]!=[24,0]
            or float(info["stream"]["duration"])!=len(seq)*3 or "driver.mp4" not in info["files"]):
        raise ValueError("Incorrect chapters")
    for j,c in enumerate(seq):
        if c["start"]!=3*j or c["poster"] not in info["files"]:raise ValueError("Missing video segment")
        c["poster"]=link(movie/c["poster"])
    return dict(chapters=seq,file=link(movie/"driver.mp4")),info


def item(src,model,movie,report,dest):
    rec=checked(model,"result.json")
    stats=read(report/"motion.json")
    clips,info=chapters(movie)
    if (info["model"]!=sha(model/"bundle.json") or info["reference"]!=rec["source"]
            or stats["model"]!=sha(model/"result.json") or rec["name"]!=src.name):
        raise ValueError("Incorrect video or motion test")
    parts={k:link(model/(k+".glb")) for k in ("assembly","driver","cart")}
    scores=stats["scores"]
    return dict(name=TITLES[UNITS.index(src.name)],parts=parts,summary=rec["summary"],tracks=[clips],
                photos=photos(src,dest),changes=rec["temporal"]["all"],shared=rec["driver"]["influences"]["shared"],
                motion={k:scores[k] for k in ("before","after","improved")},audit=link(report/"motion.json"))


def build(src,model,movie,report,dest):
    dest.mkdir(exist_ok=False,parents=True)
    data=dict(kind="stance",units=[item(*(output_folder(path,name) for path in (src,model,movie,report)),dest)
                                  for name in UNITS])
    template=Path(__file__).with_name("chariot_review.html").read_text(encoding="utf-8")
    if template.count("__DATA__")!=1:raise ValueError("Check template")
    page=template.replace("__DATA__",json.dumps(data,ensure_ascii=False).replace("<","\\u003c"))
    (dest/"index.html").write_text(page,encoding="utf-8")
    save(dest/"review.json",dict(data,files={p.name:sha(p) for p in dest.iterdir()}))
    print(dest,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("source","model","movie","report","output"):parser.add_argument(arg)
    args=parser.parse_args()
    build(args.source,args.model,args.movie,args.report,output_folder(args.output,"chariots"))