"""Audit independent horse imports, sole stability and the registered cavalry gait."""
import argparse

import numpy as np

from night_worker import save,sha
from refine_action_bundle import checked
from refine_cart_views import light
from refine_fit import Skin
from refine_haunch import resample,fit_rear
from refine_source import output_folder
from refine_steed_anchor import groups


def ground(before,after):
    if (before.shape!=after.shape or not len(before) or not np.isfinite(before).all()
            or not np.isfinite(after).all()):raise ValueError("Check timestamps and positions")
    # Use the same vertices on every key. Equal minimum height alone can hide a slide.
    support=before[:,:,2].min(0)<3.99
    if not support.any():raise ValueError("Check support region")
    delta=np.linalg.norm(after-before,axis=2)
    floor=before[:,:,2].min(1)
    peak=float(delta[:,support].max())
    change=float(np.abs(after[:,:,2].min(1)-floor).max())
    if max(peak,change)>.001:raise ValueError("Foot motion changed")
    return dict(count=int(support.sum()),floor_range=[float(floor.min()),float(floor.max())],
                support_shift=peak,floor_change=change,mean=float(delta.mean()),peak=float(delta.max()))


def distances(target,positions,groups):
    error=np.linalg.norm(positions-target,axis=2)
    if (not np.isfinite(error).all() or groups.ndim!=2 or len(groups)!=6 or
            not (groups.sum(1)>0).all()):raise ValueError("Check leg groups")
    return (error@groups.T)/groups.sum(1)


def audit(model,dest,source,horse):
    name=model.name
    rec=checked(model,"actors.json")
    src=output_folder(rec["rig"],name)
    previous=output_folder(rec["previous"],name)
    if (not rec.get("horse") or sha(previous/"actors.json")!=rec["original"] or
            sha(src/"result.json")!=rec["source"]):raise ValueError("Rig mismatch")
    checked(previous,"actors.json")
    tag=np.load(src/"standing.npz")["roles"]
    prior=np.load(previous/"blender.npy")
    final=np.load(model/"blender.npy")
    take=np.char.startswith(tag,"Horse")
    if len(final)!=45 or not take.any():raise ValueError("Incomplete team")
    table={t:ground(prior[:,tag==t],final[:,tag==t]) for t in np.unique(tag[take])}
    report=dict(source=sha(model/"actors.json"),ground=table)
    if name=="chariot_archer":
        bridge=output_folder(source,name)
        donor=output_folder(horse,"heavy_cavalry")
        info=checked(bridge,"result.json")
        checked(donor,"result.json")
        if info["reference"]!=sha(donor/"result.json"):raise ValueError("Check donor")
        part=np.load(bridge/"bridge.npz")["b"]
        if not take[-len(part):].all():raise ValueError("Check the registered hindquarters")
        target=fit_rear(resample(donor)[:,part].copy())
        sk=Skin.load(src/"skin.npz")
        labels,_,weights=groups(sk,len(part))
        before,after=[distances(target,p[:,-len(part):],weights) for p in (prior,final)]
        if rec.get("plume") or rec.get("flank"):
            if not np.array_equal(prior[:,-len(part):],final[:,-len(part):]):
                raise ValueError("Transferred hindquarters changed")
            report.update(fixed_rear=len(part))
        elif (after.mean(0)>=before.mean(0)).any():raise ValueError("Check leg motion after import")
        report.update(names=labels,before=before.mean(0).tolist(),after=after.mean(0).tolist(),
                      phases_before=before.tolist(),phases_after=after.tolist(),donor=info["reference"])
        print(labels,before.mean(0),after.mean(0),flush=True)
    print(name,table,flush=True)
    dest.mkdir(exist_ok=False,parents=True)
    save(dest/"proof.json",dict(report,files={}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("dest")
    parser.add_argument("names",nargs="+")
    parser.add_argument("--bridge",default="haunch_v1215")
    parser.add_argument("--donor",default="replay_v1038")
    args=parser.parse_args()
    light()
    for unit in args.names:
        audit(output_folder(args.model,unit),output_folder(args.dest,unit),args.bridge,args.donor)