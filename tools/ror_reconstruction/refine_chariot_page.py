"""One local, seekable review of the exported walking rigs and the observations behind them."""
from pathlib import Path
import argparse
import json
from urllib.parse import quote

from night_worker import sha,save
from refine_action_bundle import checked
from refine_asset_gallery import NAMES
from refine_source import output_folder


def link(path):
    if not path.is_file():raise FileNotFoundError(path)
    return "../../"+quote(path.relative_to(path.parents[2]).as_posix())


def track(folder,model,kind,proof):
    detail=kind=="detail"
    manifest="video.json" if detail else "review.json"
    rec=checked(folder,manifest)
    if rec["model"]!=sha(model/"result.json") or rec["reference"]!=proof["source"]:
        raise ValueError("Check movie references")
    chapters=[]
    for i,c in enumerate(rec["chapters"]):
        d=c["view"]
        mode=c.get("mode","compare")
        p=c.get("poster_phase",28 if d==16 else 6)
        name=(mode+"_" if "mode" in c else "D")+f"{d:02}.png"
        if c["start"]!=3*i or not 1<=p<=45 or name not in rec["files"]:raise ValueError("Bad chapter")
        chapters.append(dict(view=d,phase=p,mode=mode,start=c["start"],poster=link(folder/name)))
    video="detail.mp4" if detail else "walk.mp4"
    if (video not in rec["files"] or float(rec["stream"]["duration"])!=3*len(chapters)
            or int(rec["stream"]["nb_read_frames"])!=90*len(chapters)):
        raise ValueError("Wrong video length")
    return dict(chapters=chapters,file=link(folder/video))


def item(name,label,details,comparison):
    folder=output_folder(label,name)
    proof=checked(folder,"result.json")
    if proof["name"]!=name:raise ValueError("Wrong model")
    summary=proof["summary"]
    if summary["worse"] or summary["after"]["mae"]>=summary["before"]["mae"]:
        raise ValueError("Review quality before publishing")
    parts={stem:link(folder/(stem+".glb")) for stem in ("assembly","driver","cart")}
    return dict(name=NAMES[name],parts=parts,summary=summary,changes=proof["temporal"]["all"],
        tracks=[track(output_folder(v,name),folder,k,proof) for v,k in
                [(details,"detail"),(comparison,"comparison")]])


def build(label,details,comparison,evidence,dest):
    units=[item(n,label,details,comparison) for n in ("chariot_archer","chariot")]
    frames=checked(evidence,"evidence.json")
    photos=[dict(view=d,file=link(evidence/f"D{d:02}.png")) for d in frames["views"]]
    data=dict(units=units,photos=photos)
    text=Path(__file__).with_name("chariot_review.html").read_text(encoding="utf-8")
    page=text.replace("__DATA__",json.dumps(data,ensure_ascii=False).replace("<","\\u003c"))
    if text.count("__DATA__")!=1:raise ValueError("Unexpected template")
    dest.mkdir(exist_ok=False,parents=True)
    (dest/"index.html").write_text(page,encoding="utf-8")
    save(dest/"review.json",dict(data,files={"index.html":sha(dest/"index.html")}))
    print("checked",[(u["name"],[len(t["chapters"]) for t in u["tracks"]]) for u in units])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("label","details","comparison","evidence","output"):parser.add_argument(key)
    args=parser.parse_args()
    build(args.label,args.details,args.comparison,output_folder(args.evidence,"chariots"),output_folder(args.output,"chariots"))