"""Evaluate motion on corresponding surface points in the eight held directions."""
import argparse
import json
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation
from night_review import playback
from night_worker import save,sha,throttle
from refine_action_review import inputs,ACTIONS
from refine_action_track import ROTATION_SCALE
from refine_asset_diagnose import entries
from refine_source import output_folder


def posed(xyz,row,pivot):
    rot=Rotation.from_rotvec(row[3:6]/ROTATION_SCALE).as_matrix()
    return (xyz-pivot)@rot.T+pivot+row[:3]


def residuals(sample,clip,d,uv):
    xy=[d,uv[:,1],uv[:,0]]
    b=np.stack([ndi.map_coordinates(clip[:,:,:,k],xy,order=1,output=np.float64,
                mode="constant",cval=0.,prefilter=False) for k in range(4)],1)
    error=abs(sample-b[:,:3]).mean(1)
    return np.where(b[:,3]<127.,90.,np.minimum(error,90.))


def check(batch,action,study,name):
    src=output_folder(next(r for r in entries(batch)[1] if r[0]==name)[1],name)
    body=output_folder(action,name)
    dest=output_folder(study,name)
    rec=json.loads((dest/"driver.json").read_bytes())
    meta,_,clips,basis,offset=inputs(body)
    fixed=json.loads((body/"registration.json").read_bytes())
    if (sha(src/"assembly.glb")!=rec["source"] or sha(body/"body.glb")!=rec["body"]
            or sha(dest/"samples.npz")!=rec["samples"]
            or sha(src/"walk.glb")!=json.loads((src/"result.json").read_bytes())["files"]["walk.glb"]):
        raise ValueError("Check rig")
    with np.load(output_folder(meta["input"],name)/"cameras.npz") as pack:center=pack["pivot"]
    with np.load(dest/"samples.npz") as pack:
        use=pack["d"]%4==2
        d,y,x,pts,f,w=[pack[k][use] for k in ("d","y","x","pts","ids","weights")]
    base=clips["walk"][d,0,y,x,:3].astype(float)
    uv=np.column_stack([x,y])
    mat=basis[d,:2,:]
    poses=playback(src/"walk.glb")[0]/meta["scale"]
    def surface(p):
        return (poses[p,f]*w[:,:,None]).sum(1)
    if np.max(abs(surface(0)-pts))>.0005:raise ValueError("Lost material point")
    result={}
    for key in ACTIONS:
        record=rec["actions"][key]
        pad=fixed["actions"][key]
        limit=min(record["accepted"],pad["accepted"])
        values=[]
        for i,(driver,cart) in enumerate(zip(record["rows"],pad["rows"],strict=True)):
            choices=[pts,posed(pts,np.asarray(cart),center),posed(pts,np.asarray(driver),rec["pivot"])]
            if key=="walk":choices.append(surface(i))
            estimates=[]
            for pos in choices:
                q=uv+(mat*(pos-pts)[:,None]).sum(2)
                err=residuals(base,clips[key][:,i],d,q)
                estimates.append([float(np.mean(err)),float(np.mean(err<15.))])
            values.append(estimates)
        vals=np.asarray(values)
        if len(pts)<=34000 and not np.allclose(vals[:,2,0],np.array(record["rows"])[:,10],atol=.00002):
            raise ValueError("Validation mismatch")
        keep=vals[:limit].mean(0) if limit else None
        result[key]=dict(accepted=limit,rows=values,means=None if not limit else keep.tolist())
        print(name,key,len(pts),limit,np.round(keep,4) if limit else None,flush=True)
    save(dest/"motion.json",dict(source=sha(dest/"driver.json"),held=len(pts),
        labels=["fixed","cart","independent","walk_glb"],actions=result))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("batch")
    parser.add_argument("actions")
    parser.add_argument("study")
    parser.add_argument("names",nargs="+",choices=("chariot_archer","chariot","scythed_chariot"))
    args=parser.parse_args()
    throttle(1)
    for name in args.names:check(args.batch,args.actions,args.study,name)