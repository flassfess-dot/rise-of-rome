"""Show the parts of a verified painted export using the same atlas in stills and motion."""
import argparse
import json

import numpy as np

from night_hull import native
from night_worker import save,sha,throttle
from refine_cabin_review import encode,frame,panels
from refine_cart_error import survey
from refine_cart_gallery import HTML,MODES,PHASE,UNITS,render_stills,view_record
from refine_cart_palette_review import load_item
from refine_cart_publish import stage
from refine_source import ASSETS,ROOT,discover,output_folder


def read(path):
    return json.loads(path.read_bytes())


def inspect(edition,previous,name):
    folder=output_folder(edition,name)
    if previous==edition or (folder/"compare.mp4").exists() or (folder/"verified.json").exists():
        raise ValueError("Choose a fresh painted comparison")
    seq,track,atlas,measures,info,before=load_item(folder,discover(ASSETS)[name],previous)
    old=read(output_folder(previous,name)/"colour.json")
    parts,src,proof=stage(info["previous"],name)
    if (old["files"]["assembly.glb"]!=info["comparison"] or
            not all(sha(parts/p)==digest for p,digest in proof["files"].items())):
        raise ValueError("Check prior colour and split geometry")
    now=(*track[:3],atlas,track[4])
    with np.load(parts/"groups.npz") as pack,np.load(src/"standing.npz") as standing:
        role=pack["group"][pack["weld"]]
        labels=standing["roles"][pack["weld"]]
    if not np.array_equal(role==1,labels=="Driver"):
        raise ValueError("Check driver assignment")
    lib=native(ROOT)
    def picture(d,p):
        return frame(panels(lib,seq,before,now,role,d,p,labels,name),d,p,True,name)
    sources=[info["comparison"],info["geometry"],info["files"]["assembly.glb"]]
    encode(folder,picture,sources)
    render_stills(seq,src,folder,atlas)
    survey(seq,src,parts,PHASE,output=folder)
    film=read(folder/"compare.json")
    if (film["views"]!=proof["views"] or film["period"]!=45 or film["frames"]!=720
            or film["sources"]!=sources or film["sha256"]!=sha(folder/"compare.mp4")):
        raise ValueError("Check exploded views")
    files=["compare.json","compare.mp4","errors.json","stills.json","turn7.webp","colour.json"]
    files.extend(f"D{d:02}.png" for d in proof["views"])
    files.extend(read(folder/"stills.json")["files"])
    stats=measures.mean((0,1))
    if not np.allclose(stats,[old["scores"]["after"],info["scores"]["after"]]):
        raise ValueError("Check colour readings")
    report=dict(name=name,source=proof["source"],parts=proof["parts"],assembly=proof["assembly"],
                views=proof["views"],motion=proof["motion"],dense=proof["dense"],
                driver_end_vertices=proof["driver_end_vertices"],baseline=previous,painted=sources[-1],
                previous=dict(mean=old["scores"]["silhouette"],rgb_mae=float(stats[0])),
                current=dict(mean=info["scores"]["silhouette"],rgb_mae=float(stats[1])),
                files={**info["files"],**{p:sha(folder/p) for p in files}})
    save(folder/"verified.json",report)
    print("Painted parts",name,stats,flush=True)


def page(folder,movie):
    rows=[]
    files=[]
    for name,title in UNITS.items():
        dest=folder/name
        proof=read(dest/"verified.json")
        film=read(dest/"compare.json")
        info=read(dest/"colour.json")
        if (proof["baseline"]!=movie["compare"] or film["sources"][::2]!=movie["sources"][name]
                or proof["painted"]!=info["files"]["assembly.glb"] or proof["painted"]!=film["sources"][2]
                or proof["parts"]["output"]!=info["source"] or film["sources"][1]!=info["geometry"]
                or proof["files"]["compare.mp4"]!=film["sha256"] or proof["views"]!=film["views"]):
            raise ValueError("Check matching comparisons")
        rows.append(view_record(name,title,dest,proof,read(dest/"stills.json")))
        files.append(dest/"verified.json")
        files.extend(dest/p for p in proof["files"] if p!="colour.json" and p not in info["files"])
    links='<a href="index.html">Сравнение цвета</a>'
    if (folder/"overview.json").is_file():links+='<a href="overview.mp4">Все три в движении</a>'
    if (folder/"separate.json").is_file():
        from refine_detach_gallery import entries
        files.extend(entries(folder,movie))
        for row in rows:row["separate"]=True
        if folder/"lining.png" in files:
            links+='<a href="lining.png">Внутренняя окраска до и после</a>'
            for row in rows:row["lining"]=True
    text=HTML
    if folder/"lining.png" in files:
        text=text.replace("В полной сборке тени на полу сохранены.",
            "На внутренней стенке продолжены полосы с боковин. Кнопка «Текстура из сборки» возвращает исходную стенку и тени под ступнями.")
    text=text.replace("%%OVERVIEW%%",links).replace("%%UNITS%%",json.dumps(rows,ensure_ascii=False))
    text=text.replace("%%MODES%%",json.dumps(MODES,ensure_ascii=False))
    path=folder/"parts.html"
    path.write_text(text,encoding="utf-8")
    return [path,*files]


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("edition")
    parser.add_argument("previous")
    parser.add_argument("names",nargs="+",choices=tuple(UNITS))
    args=parser.parse_args()
    throttle(1)
    for name in args.names:inspect(args.edition,args.previous,name)