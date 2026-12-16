"""Audit full-frame silhouettes, cart detail and rear motion using imports."""
import argparse
import numpy as np
from scipy import ndimage as ndi

from night_worker import save,sha,throttle
from refine_actor_stage import Stage
from refine_actor_verify import compare
from refine_action_bundle import checked
from refine_export import metrics
from refine_silhouette_publish import evaluate
from refine_source import output_folder


def inputs(model):
    rec=checked(model,"actors.json")
    name=model.name
    prev=output_folder(rec["previous"],name)
    if sha(prev/"actors.json")!=rec["original"]:raise ValueError("Check prior actors")
    a=Stage(output_folder(rec["parent"],name),prev)
    b=Stage(output_folder(rec["rig"],name),model)
    if a.names!=b.names:raise ValueError("Actor set changed")
    changed=a.names[2] if rec.get("person") else "chariot"
    if rec.get("horse"):changed="horse"
    if (rec.get("person") or rec.get("horse")) and not np.array_equal(a.plate,b.plate):
        raise ValueError("Changed the occupied cart")
    for key in a.names:
        if key=="horse" and "clearance" in rec:
            active=np.array(rec["clearance"]["changed"],int)
            roles=np.load(output_folder(rec["rig"],name)/"standing.npz")["roles"]
            dx=np.linalg.norm(a.positions-b.positions,axis=2).max(0)
            dx[np.char.startswith(roles,"Wheel.")]=0.
            if (not np.all(roles[active]=="Horse.R") or dx.max()>.065
                    or np.delete(dx,active).max()>.001):
                raise ValueError("Check local clearance change")
            continue
        if key!=changed and sha(prev/(key+".glb"))!=sha(model/(key+".glb")):
            raise ValueError("Changed "+key)
    return a,b


def wheel_ids(rig):
    labels=np.load(rig/"standing.npz")["roles"]
    return [np.flatnonzero(labels==key) for key in ("Wheel.R","Wheel.L")]


def audit(model,dest,samples,wood=False):
    rec=checked(model,"actors.json")
    before,stage=inputs(model)
    rig=output_folder(rec["rig"],model.name)
    person=rec.get("person",False)
    horse=rec.get("horse",False)
    if horse:
        labels=np.load(rig/"standing.npz")["roles"]
        ids=np.flatnonzero(np.char.startswith(labels,"Horse"))
        if not len(ids):raise ValueError("Missing horse")
    elif person:
        labels=np.load(rig/"standing.npz")["roles"]
        ids=np.flatnonzero(labels=="Driver")
        if not len(ids):raise ValueError("Missing driver")
    elif wood:
        from refine_wood_fit import EDIT
        labels=np.load(rig/"standing.npz")["roles"]
        ids=np.flatnonzero(np.isin(labels,EDIT)&(labels!="Deck"))
        if not len(ids):raise ValueError("Incomplete frame")
    else:
        ids=np.concatenate(wheel_ids(rig))
        if len(ids)<5000:raise ValueError("Incomplete wheels")
    stats=np.zeros((32,45,2,3))
    nearby=np.zeros((32,45,2,4),int)
    seq=stage.seq
    rear=None
    if model.name=="chariot_archer":
        refs=np.load(samples/"walk_4.npy",mmap_mode="r")[24,:,:,:,3]>127
        rear=[compare(s,refs) for s in (before,stage)]
        if rear[0]["same"]!=45 or rear[1]["same"]!=45:raise ValueError("Lost alternate hip motion")
    idx,tri,uv,image=before.actors["horse" if horse else before.names[2] if person else "chariot"]
    m=np.isin(idx,ids)
    f=tri[m[tri].all(1)]
    from night_hull import render
    for d in range(32):
        original,updated=before.projected(d),stage.projected(d)
        for t,(left,right) in enumerate(zip(original,updated,strict=True)):
            frame=seq.frame(d,t)
            views=[before.draw(left),stage.draw(right)]
            truth=np.asarray(frame)[:,:,3]>127
            for i,view in enumerate(views):stats[d,t,i]=metrics(frame,view)
            # Fixed reference region around the old part projection, including the
            # edges of the openings. The whole unit remains the comparison target.
            patch=render(stage.lib,left[idx],f,uv,image,seq.orbit.canvas_size)[:,:,3]>127
            region=ndi.maximum_filter(patch,size=13 if wood or person or horse else 7)
            for i,view in enumerate(views):
                hit=view[:,:,3]>127
                nearby[d,t,i]=[(region&truth&~hit).sum(),(region&~truth&hit).sum(),
                               (region&truth&hit).sum(),(region&(truth|hit)).sum()]
        if d%8==7:print(model.name,d+1,flush=True)
    summary=evaluate(stats)
    local=[]
    for i in range(2):
        missing,extra,hit,union=nearby[:,:,i].mean((0,1))
        local.append(dict(missing=float(missing),extra=float(extra),mean=float(missing+extra),overlap=float(hit/union)))
    print(model.name,summary,local,flush=True)
    dest.mkdir(exist_ok=False,parents=True)
    key="horse" if horse else "person" if person else "wood" if wood else "rims"
    np.savez(dest/"scores.npz",values=stats,**{key:nearby})
    save(dest/"audit.json",dict(source=sha(model/"actors.json"),summary=summary,rear=rear,**{key:local},
         files={"scores.npz":sha(dest/"scores.npz")}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("model","dest","samples"):parser.add_argument(arg)
    parser.add_argument("names",nargs="+")
    parser.add_argument("--wood",action="store_true")
    args=parser.parse_args()
    throttle(2)
    for name in args.names:
        audit(*(output_folder(path,name) for path in (args.model,args.dest,args.samples)),wood=args.wood)