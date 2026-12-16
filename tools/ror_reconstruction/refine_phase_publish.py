"""Publish only post-export improvements over both the inventory and the last release."""
import argparse
import numpy as np

from night_hull import native
from night_worker import sha,throttle
from refine_action_bundle import link,checked
from refine_asset_diagnose import entries
from refine_correct import phase_schedule
from refine_phase_motion import summary,smoothness
from refine_pitch_publish import CARTS,admit,candidate,folder
from refine_silhouette_gallery import inputs,verify,combine
from refine_silhouette_publish import check,evaluate,publish,read
from refine_silhouette_review import movie
from refine_source import ROOT,ASSETS,discover,output_folder


def gate(baseline,delta,motion):
    if not admit(baseline) or not admit(delta):return "frame"
    if any(not (0<=motion[k][1]<motion[k][0]) for k in ("outline","rgb")):return "motion"
    return "accepted"


def transitions(path,frames,stored):
    data=np.load(path)
    if (data.shape!=(32,frames//32,6) or data.dtype!=np.int64 or np.any(data<0)
            or not np.all(data[:,:,0]>=data[:,:,1]) or data[:,:,1].min()==0
            or np.any(data[:,:,2:4]>2*data[:,:,0:1]) or np.any(data[:,:,4:]>1530*data[:,:,1:2])
            or summary(data)!=stored["all"] or summary(data[:,[-1]])!=stored["seam"]):
        raise ValueError("Check temporal measurements")


def phase_model(row,unit,old,run,fit_label):
    name=row[0]
    prior=output_folder(old["version"],name)
    current=output_folder(run,name)
    metadata=checked(current,"result.json")
    result=check(row,unit,current,[fit_label])
    fit_path=output_folder(fit_label,name)
    fit=read(fit_path/"fit.json")
    seed=dict(version=old["version"],record=old["checked"],digest=old["digest"])
    if (metadata["phase_reference"]!=seed or fit["phase_reference"]!=seed
            or metadata["texture"]["previous"]!=seed["digest"] or result["knots"]*32!=old["frames"]
            or result["frames"]!=old["frames"] or metadata["source"]!=old["original"]
            or "transitions.npy" not in metadata["files"] or fit["cap"]>.41001):
        raise ValueError("Incompatible phase parent")
    n=result["knots"]
    geo=read(current/"geometry.json")
    if geo["corrective"]["frames"]!=16*n+1 or geo["corrective"]["targets"]!=n:
        raise ValueError("Missing import verification")
    for kind in ("feature","carried"):
        if kind in geo:
            part=geo[kind]
            samples=len(part["cap_distances_px" if kind=="feature" else "palm_min_px"])
            if samples!=16*n:raise ValueError("Missing attachment samples")
            if "imported_gpu_samples" in geo and (part["blender_pair_keys"]!=n or part["rigid_samples"]!=samples):
                raise ValueError("Incomplete component checks")
    with np.load(current/"correction.npz") as p,np.load(prior/"correction.npz") as ref:
        distance=np.linalg.norm(p["points"]-ref["points"],axis=-1).max()
        if (not np.array_equal(p["weights"],phase_schedule(n,n)) or not np.array_equal(p["base"],ref["base"])
                or not abs(distance-fit["maximum"])<.0001):
            raise ValueError("Changed phase geometry")
    before=np.asarray(read(prior/"scores.json")["values"])
    values=np.asarray(read(current/"scores.json")["values"])
    if (evaluate(before)!=old["summary"] or not np.array_equal(before[:,:,0],values[:,:,0])):
        raise ValueError("Different baseline scores")
    delta=evaluate(np.stack([before[:,:,1],values[:,:,1]],2))
    if delta!=metadata["upgrade"]:raise ValueError("Wrong phase scores")
    if "polished" in metadata:
        source=metadata["polished"]
        first=output_folder(source["version"],name)
        record=checked(first,"result.json")
        if (source["record"]!=sha(first/"result.json") or record["fit"]!=result["proof"]
                or any(record["files"][f]!=metadata["files"][f] for f in ("correction.npz","geometry.json"))
                or not np.array_equal(np.asarray(read(first/"scores.json")["values"])[:,:,1,:2],values[:,:,1,:2])):
            raise ValueError("Stale colour evidence")
    if "recovery" in fit:
        recovery=fit["recovery"]
        trace=fit_path/"projected.npy"
        if (sha(output_folder(recovery["version"],name)/"fit.json")!=recovery["input"]
                or sha(trace)!=recovery["projected"] or not np.array_equal(values[:,:,1,0],np.load(trace))
                or recovery["history"][-1]["worse"]):
            raise ValueError("Check projection replay")
    motion=metadata["temporal"]
    transitions(current/"transitions.npy",old["frames"],motion)
    for k,path in [("before",prior),("after",current)]:
        measured=smoothness(path)
        if any(not np.isclose(measured[m][f],v,rtol=1.e-6,atol=1.e-8)
               for m,part in motion[k].items() for f,v in part.items()):
            raise ValueError("Different trajectory")
    result.update(phase_update=dict(previous=old["digest"],delta=delta,motion=motion))
    result["status"]=gate(result["summary"],delta,motion["all"])
    return result


def release(baseline,previous,cart_parent,groups,out):
    reference,_=inputs(previous)
    cart_sources,_=inputs(cart_parent)
    table,rows=entries(baseline)
    if (reference["source"]!=sha(table) or cart_sources["source"]!=sha(table) or
            reference["archive"]!=sha(folder(previous).with_name(previous+"_models.zip"))):
        raise ValueError("Stale inventory")
    units=discover(ASSETS)
    data={}
    for row in rows:
        name=row[0]
        old=reference["models"][name]
        if name in CARTS:
            original=candidate(row,units[name],cart_sources["models"][name],old["version"],old["fit"])
        else:
            original=check(row,units[name],output_folder(old["version"],name),[old["fit"]])
        if original!=old:raise ValueError("Different previous model "+name)
        proposals=[]
        for run,solution in groups:
            if not (output_folder(run,name)/"result.json").exists():continue
            updated=phase_model(row,units[name],old,run,solution)
            print(updated["status"],name,run,updated["summary"]["after"]["mean"],flush=True)
            if updated["status"]=="accepted":proposals.append(updated)
        def quality(p):
            x=p["summary"]["after"]
            return x["mean"],x["lowest"],-x["mae"]
        data[name]=max(proposals,key=quality) if proposals else original
    if not any("phase_update" in r for r in data.values()):raise ValueError("No improvements")
    from refine_silhouette_publish import aggregate
    print("verified collection",aggregate(data),flush=True)
    if out is None:return
    if not folder(out).with_name(out+"_batch.json").exists():publish(table,rows,data,out)
    result,_=inputs(out)
    if (result["models"]!=data or result["summary"]!=aggregate(data)
            or result["archive"]!=sha(folder(out).with_name(out+"_models.zip"))):
        raise ValueError("Release changed")


def gallery(previous,batch,old_view,comparisons,edition,observations=None):
    data,_=inputs(batch)
    _,rows=inputs(previous)
    units=discover(ASSETS)
    lib=native(ROOT)
    base=folder(edition)
    old=folder(old_view)
    evidence=base/"evidence"
    evidence.mkdir(parents=True,exist_ok=True)
    for f in ("profiles.png","confidence.png","confidence.csv"):
        link(old/"evidence"/f,evidence/f)
    for row in rows:
        name=row[0]
        record=data["models"][name]
        dest=base/name
        if "phase_update" in record:
            prior=record["phase_update"]["previous"]
            if prior!=row[-1]:raise ValueError("Check prior digest")
            part=output_folder(comparisons,name)
            if not part.exists():
                movie(lib,row,units[name],output_folder(record["version"],name),part)
            if verify(record,part)["reference"]!=prior:raise ValueError("Different clip pair")
        else:
            part=old/name
            if "incremental" in record:link(old/"evidence"/(name+".mp4"),evidence/(name+".mp4"))
        info=verify(record,part)
        dest.mkdir(exist_ok=True)
        for f in ("review.json",*info["files"]):link(part/f,dest/f)
        verify(record,dest)
    sources=None
    if observations:
        from refine_action_evidence import collect_evidence
        sources=collect_evidence(*observations,base,data["models"])
    combine(batch,edition,sources=sources)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("baseline")
    parser.add_argument("previous")
    parser.add_argument("cart_parent")
    parser.add_argument("--group",nargs=2,action="append",metavar=("EXPORT","FIT"))
    parser.add_argument("--publish")
    parser.add_argument("--gallery",nargs=4,metavar=("BATCH","OLD_VIEW","COMPARISONS","VIEW"))
    parser.add_argument("--observations",nargs=2,metavar=("CATALOG","OBSERVATIONS"))
    args=parser.parse_args()
    throttle(2)
    if args.gallery:
        if args.group or args.publish:parser.error("Publish the batch before making the gallery")
        gallery(args.previous,*args.gallery,observations=args.observations)
    else:
        if args.observations:parser.error("Use --observations only for galleries")
        if not args.group:parser.error("Specify candidate directories")
        release(args.baseline,args.previous,args.cart_parent,args.group,args.publish)