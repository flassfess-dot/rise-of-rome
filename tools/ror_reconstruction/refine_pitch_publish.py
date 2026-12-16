"""Verify every link to the previous archive, then publish only accepted cart updates."""
import argparse
import numpy as np

from night_hull import native
from night_worker import sha,throttle
from refine_action_bundle import link,checked
from refine_asset_diagnose import entries
from refine_silhouette_gallery import inputs,verify,combine
from refine_silhouette_publish import accept,check,check_clock,evaluate,publish,read
from refine_silhouette_review import movie
from refine_source import ROOT,ASSETS,discover,output_folder

CARTS=("chariot_archer","chariot","scythed_chariot")


def folder(label):
    return output_folder(label,"report").parent


def admit(stats):
    before,after=stats["before"],stats["after"]
    # Preserve the no-loss check on each individual silhouette. A lower
    # aggregate colour error cannot compensate for a reduced silhouette.
    return accept(stats)=="accepted" and after["mae"]<before["mae"]


def verify_fit(name,version):
    src=output_folder(version,name)
    fit=checked(src,"fit.json")
    if (fit["name"]!=name or fit["samples"]!=5760 or not fit.get("tuning")
            or fit["tuning"]["max_change"]>.4502):
        raise ValueError("Check pose optimisation")
    checks=fit["tuning"]["checks"][-1]
    if (checks["contacts"] or checks["unsafe"] or checks["acceleration_px"]>.65001
            or checks["support_px"]>.30):
        raise ValueError("Check contact or support")
    for item in [checks,fit["checks"],fit.get("correction_checks",fit["checks"])]:
        if (item["area_min"]<.42999 or item["edge_min"]<.69999 or item["edge_max"]>1.30001
                or item.get("samples",720)!=720):
            raise ValueError("Check metric bounds")
    if fit.get("previous_label"):
        prior=output_folder(fit["previous_label"],name)
        prev=checked(prior,"fit.json")
        if (sha(prior/"fit.json")!=fit["previous"] or prev["source"]!=fit["source"]
                or prev["tuning"]!=fit["tuning"]):
            raise ValueError("Incompatible refinement")
    with np.load(src/"pitch.npz") as a:
        if fit["verify"]!=np.unique(a["hits"][:,0]).tolist():
            raise ValueError("Missing validation of flagged intervals")
    return fit


def candidate(row,unit,old,version,fit_label):
    name=row[0]
    prior=output_folder(old["version"],name)
    current=output_folder(version,name)
    fit=verify_fit(name,fit_label)
    record=checked(current,"result.json")
    files=record["files"]
    if (record["name"]!=name or record["parent"]!=old["version"]
            or sha(output_folder(fit_label,name)/"fit.json")!=record["fit"]
            or old["digest"]!=record["source"] or fit["source"]!=record["source"]
            or record["replay"]>.008 or record["rotation"]>.0003
            or any(files[k]!=fit["files"][k] for k in ("skin.npz","correction.npz","pitch.npz"))):
        raise ValueError("Changed source or export")
    for key in ["assembly","walk","cart","driver"]:
        issues=read(current/f"{key}.validation.json")["issues"]
        if issues["numErrors"] or issues["numWarnings"]:raise ValueError("Invalid glTF")
        check_clock(current/f"{key}.glb",45,unit)
    assembly=read(current/"assembly.json")
    split=read(current/"split.motion.json")
    geo=read(current/"geometry.json")
    suspects=read(current/"additional.json")["samples"]
    if ([t for t,n in suspects]!=fit["verify"] or any(n for t,n in suspects)
            or len(geo["crossing_pairs"])!=720 or any(geo["crossing_pairs"])
            or geo["topology"]["rest_crossing_pairs"] or geo["loop_error_m"]>1.e-5
            or geo["bones"]!=int(row[2]) or geo["corrective"]["position_error_px"]>.008
            or any(geo["rolling"]["max_pairs"]) or geo["rolling"]["rigid_error_px"]>.001
            or geo["rolling"]["axis_dot"]<.9999):
        raise ValueError("Unverified geometry")
    if (not 1.94<assembly["low"]<=assembly["high"]<2.02 or assembly["minimum"]<=40.
            or assembly["sole"]!=40 or len(assembly["values"])!=46 or assembly["max_error"]>=.008
            or split["checked"]!=91 or max(split["separation_error_px"],split["source_error_px"])>=.008):
        raise ValueError("Driver seating or synchronisation")
    before=np.asarray(read(prior/"scores.json")["values"])
    values=np.asarray(read(current/"scores.json")["values"])
    if (values.shape!=(32,45,2,3) or not np.array_equal(before[:,:,1],values[:,:,0])
            or evaluate(values)!=record["summary"] or evaluate(before)!=old["summary"]):
        raise ValueError("Score chain")
    stats=evaluate(np.stack([before[:,:,0],values[:,:,1]],axis=2))
    print(name,record["summary"],flush=True)
    if not admit(record["summary"]) or not admit(stats):
        raise ValueError("Declined change "+name)
    with np.load(current/"correction.npz") as p:count=len(p["shape"])
    return dict(summary=stats,version=version,fit=fit_label,knots=count,frames=1440,
                imported=720,samples=5760,local=(fit.get("local") or {}).get("local",0),proof=record["fit"],
                checked=sha(current/"result.json"),digest=files["assembly.glb"],original=row[-1],status="accepted",
                imported_keys=720,rechecks=len(suspects),parent=old["version"],incremental=record["summary"])


def build(baseline,previous,replacements,batch):
    prior,_=inputs(previous)
    table,rows=entries(baseline)
    if prior["source"]!=sha(table):raise ValueError("Check historical baseline")
    units=discover(ASSETS)
    data={}
    for row in rows:
        name=row[0]
        old=prior["models"][name]
        version=output_folder(old["version"],name)
        if check(row,units[name],version,[old["fit"]])!=old:
            raise ValueError("Unexpected baseline "+name)
        data[name]=candidate(row,units[name],old,*replacements[name]) if name in replacements else old
    if not folder(batch).with_name(batch+"_batch.json").exists():publish(table,rows,data,batch)
    actual,_=inputs(batch)
    if (actual["models"]!=data or actual["archive"]!=sha(folder(batch).with_name(batch+"_models.zip"))):
        raise ValueError("Release changed")
    print(batch,actual["summary"],actual["archive"],flush=True)


def gallery(batch,baseline,previous_view,comparisons,out):
    old=folder(previous_view)
    base=folder(out)
    data,_=inputs(batch)
    rows={r[0]:r for r in entries(baseline)[1]}
    units=discover(ASSETS)
    lib=native(ROOT)
    evidence=base/"evidence"
    evidence.mkdir(parents=True,exist_ok=True)
    link(old/"evidence"/"profiles.png",evidence/"profiles.png")
    for leaf in ["confidence.png","confidence.csv"]:link(old/"evidence"/leaf,evidence/leaf)
    if not data["models"]["chariot_archer"].get("incremental"):
        motion=checked(old/"evidence","motion.json")
        for f in ["motion.json",*motion["files"]]:link(old/"evidence"/f,evidence/f)
    for name,item in data["models"].items():
        dest=base/name
        if "incremental" in item:
            pair=output_folder(comparisons,name)
            previous=output_folder(item["parent"],name)
            report=verify(item,pair)
            if report["reference"]!=sha(previous/"assembly.glb"):
                raise ValueError("Check preceding comparison")
            link(pair/"walk.mp4",evidence/(name+".mp4"))
            if not dest.exists():
                movie(lib,rows[name],units[name],output_folder(item["version"],name),dest,
                      extended=True,previous=output_folder(item["parent"],name))
        else:
            review=verify(item,old/name)
            dest.mkdir(exist_ok=True)
            for f in ["review.json",*review["files"]]:link(old/name/f,dest/f)
        verify(item,dest)
    combine(batch,out)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("baseline")
    parser.add_argument("previous")
    parser.add_argument("batch")
    parser.add_argument("--add",nargs=3,action="append",metavar=("CART","EXPORT","FIT"))
    parser.add_argument("--gallery",nargs=3,metavar=("PRIOR","COMPARISONS","OUT"))
    args=parser.parse_args()
    throttle(2)
    if args.gallery:
        if args.add:parser.error("Build models first")
        gallery(args.batch,args.baseline,*args.gallery)
    else:
        changes={name:(model,fit) for name,model,fit in args.add or []}
        if not changes or len(changes)!=len(args.add) or not set(changes).issubset(CARTS):
            parser.error("Provide one export and fit per changed cart")
        build(args.baseline,args.previous,changes,args.batch)