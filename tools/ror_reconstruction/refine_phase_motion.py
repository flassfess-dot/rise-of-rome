"""Cross-check consecutive GLB renders against the source, including the loop boundary."""
import argparse
import numpy as np

from night_hull import native
from night_review import playback,pairs
from night_worker import save,sha,throttle
from refine_action_bundle import checked
from refine_source import ROOT,ASSETS,PixelCentre,discover,output_folder


def derivatives(x):
    first=np.roll(x,-1,axis=0)-x
    second=first-np.roll(first,1,axis=0)
    return dict(speed_rms=float(np.sqrt(np.mean(np.sum(first**2,axis=-1)))),
                acceleration_rms=float(np.sqrt(np.mean(np.sum(second**2,axis=-1)))),
                acceleration_p99=float(np.quantile(np.linalg.norm(second,axis=-1),.99)))


def smoothness(p):
    with np.load(p/"correction.npz") as pack:
        q,w=pack["shape"],pack["weights"]
        xyz=pack["points"]
        applied=(w@q.reshape(len(q),-1)).reshape(xyz.shape)
        return dict(offsets=derivatives(applied),surface=derivatives(xyz))


def transition(prev,next_):
    """Compare signed changes to separate a moving contour from a static mismatch."""
    if len(prev)!=3 or len(next_)!=3:raise ValueError("Expected source, prior, trial")
    a,b=[[np.asarray(p) for p in imgs] for imgs in (prev,next_)]
    if not all(p.shape==a[0].shape and p.ndim==3 and p.shape[-1]==4 for p in a+b):
        raise ValueError("Frame mismatch")
    old=[p[:,:,3]>127 for p in a]
    new=[p[:,:,3]>127 for p in b]
    inside=np.logical_and.reduce(old+new)
    union=np.logical_or.reduce(old+new)
    pixels=np.flatnonzero(inside)
    count=int(len(pixels))
    area=int(np.count_nonzero(union))
    if not count:raise ValueError("No common surface")
    # int16 avoids uint8 overflow, including two opposite RGB changes.
    masks=[y.astype(np.int8)-x for x,y in zip(old,new)]
    def selected(p):return p.reshape(-1,4)[pixels,:3]
    colours=[selected(y).astype(np.int16)-selected(x) for x,y in zip(a,b)]
    def error(diff):
        return [int(np.abs(p-diff[0]).sum()) for p in diff[1:]]
    return [area,count,*error(masks),*error(colours)]


def summary(data):
    area,common,*_=np.sum(data,axis=(0,1))
    terms=data[:,:,2:].sum((0,1))/[area,area,3*common,3*common]
    return dict(samples=int(data.shape[0]*data.shape[1]),coverage=int(area),common=int(common),
                outline=terms[:2].tolist(),rgb=terms[2:].tolist(),
                improved=(data[:,:,[3,5]]<data[:,:,[2,4]]).sum((0,1)).tolist(),
                worse=(data[:,:,[3,5]]>data[:,:,[2,4]]).sum((0,1)).tolist())


def replay(lib,seq,old,new,before=None,after=None,*,retopology=False):
    """Only allow independent index buffers for a verified surface replacement."""
    if retopology and (before is None or after is None):
        raise ValueError("Check both score tables after a topology edit")
    if not retopology and not all(np.array_equal(old[i],new[i]) for i in [1,2]):
        raise ValueError("Incompatible indices or UV")
    from refine_export import metrics
    data=np.empty((32,seq.period,6),np.int64)
    for d in range(32):
        frames=zip(pairs(lib,seq,old,30,d),pairs(lib,seq,new,30,d),strict=True)
        for i,((ref,a),(_,b)) in enumerate(frames):
            now=tuple(map(np.asarray,(ref,a,b)))
            if after is not None:
                if not np.allclose(metrics(now[0],now[1]),before[d,i],rtol=0.,atol=.000001):
                    raise ValueError("Different source metrics")
                after[d,i]=metrics(now[0],now[2])
            if not i:first=now
            else:data[d,i-1]=transition(previous,now)
            previous=now
        if i+1!=seq.period:raise ValueError("Short clip")
        data[d,-1]=transition(previous,first)
    return data


def assess(lib,unit,folder,dest):
    record=checked(folder,"result.json")
    earlier=record["phase_reference"]
    parent=output_folder(earlier["version"],unit.name)
    prior=checked(parent,"result.json")
    if (prior["files"]["walk.glb"]!=earlier["digest"] or sha(parent/"result.json")!=earlier["record"]
            or record["source"]!=prior["source"] or record["name"]!=unit.name):
        raise ValueError("Different phase reference")
    dest.mkdir(parents=True,exist_ok=True)
    file=dest/"temporal.json"
    if file.exists():
        info=checked(dest,file.name)
        if info["record"]!=sha(folder/"result.json"):raise ValueError("Stale comparison")
        print(unit.name,info["all"],flush=True)
        return
    seq=PixelCentre(unit)
    old,new=[playback(p/"walk.glb") for p in (parent,folder)]
    data=replay(lib,seq,old,new)
    path=dest/"transitions.npy"
    np.save(path,data)
    result=dict(name=unit.name,record=sha(folder/"result.json"),source=earlier,all=summary(data),
                seam=summary(data[:,[-1]]),before=smoothness(parent),after=smoothness(folder),
                files={path.name:sha(path)})
    save(file,result)
    print(unit.name,result["all"],result["before"]["surface"],result["after"]["surface"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("models")
    parser.add_argument("output")
    parser.add_argument("names",nargs="+")
    args=parser.parse_args()
    throttle(2)
    units=discover(ASSETS)
    lib=native(ROOT)
    for name in args.names:
        assess(lib,units[name],output_folder(args.models,name),output_folder(args.output,name))