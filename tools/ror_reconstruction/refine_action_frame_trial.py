"""Test one shared, symmetric inward correction from additional clips against the full walk."""
import argparse
import json
import numpy as np
from scipy.spatial import cKDTree

from night_hull import native,render
from night_review import similarity
from night_worker import sha,save,throttle
from refine_action_review import ACTIONS,NAMES,UNITS,inputs
from refine_action_boundaries import marks
from refine_asset_diagnose import entries,load_export
from refine_source import ROOT,ASSETS,output_folder,discover
from rig_gltf import read_mesh


def acceptable(xyz,tri,ids,shift):
    # Check the two end panels even when adjacent faces have split normals/UV.
    if tri is None:return np.ones(len(shift),bool)
    ids=np.asarray(ids)
    selected=cKDTree(xyz[ids]).query(xyz)[0]<.0004
    indices=tri[selected[tri].any(1)]
    if not len(indices):raise ValueError("Missing affected faces")
    q=xyz[indices][None]+selected[indices][None,:,:,None]*shift[:,None,None,:]
    normal=np.cross(q[:,:,1]-q[:,:,0],q[:,:,2]-q[:,:,0])
    area=np.linalg.norm(normal,axis=2)
    if np.any(shift[0]) or np.min(area[0])<1e-10:raise ValueError("Invalid reference")
    # Keep at least 60 percent of each face and limit change of orientation.
    dot=(normal*normal[:1]).sum(2)
    return ((area>=.60*area[:1])&(dot>=.70*area*area[:1])).all(1)


def search(entry,ids,axis,protect=False):
    record,(v,_,_,_,tracks),images,basis,offset=entry
    options=np.array([(u*.5,w*.5) for u in range(6) for w in range(6) if u*u+w*w<=25 and (axis!=0 or u==0)])
    if protect:
        if axis!=1:raise ValueError("Rear members only")
        shift=np.column_stack([np.zeros(len(options)),-options[:,0],options[:,1]])
        solid=acceptable(v/record["scale"],entry[1][1],ids,shift)
        options=options[solid]
    # Keep both ends symmetric. On a cross member only its lower face may move.
    pos=np.repeat((v[ids]/record["scale"])[None],len(options),0)
    if axis==1:pos[:,:,1]-=options[:,0,None]
    if axis==2:pos[:,:,0]-=np.sign(pos[:,:,0])*options[:,0,None]
    pos[:,:,2]+=options[:,1,None]
    table=np.zeros((len(options),4,2))
    for j,key in enumerate(ACTIONS):
        _,t,r=tracks[NAMES[key]]
        p=pos[:,None]@r[None,:-1].transpose(0,1,3,2)+t[None,:-1,None]/record["scale"]
        for d in range(32):
            q=np.floor(p@basis[d,:2].T-offset[d]).astype(int)
            if q.min()<0 or q.max()>=images[key].shape[2]:raise ValueError("Clipped candidate")
            a=images[key][d,np.arange(p.shape[1])[None,:,None],q[:,:,:,1],q[:,:,:,0],3]
            held=int(d%4==2)
            table[:,j,held]+=(a<=127).mean((1,2))/(8 if held else 24)
    # Choose once on the same 24 directions. Keep the 8 others for diagnostics.
    cost=table[:,:,0].mean(1)+.00085*(options**2).sum(1)
    win=int(cost.argmin())
    return options[win],dict(offset=options[win].tolist(),initial=table[0].tolist(),final=table[win].tolist())


def test(lib,unit,row,action,evidence,output):
    name=row[0]
    dest=output_folder(output,name)
    body=output_folder(action,name)
    data=output_folder(evidence,name)
    meta=json.loads((data/"evidence.json").read_bytes())
    if meta["source"]!=sha(body/"body.glb") or meta["samples"]!=sha(data/"evidence.npz"):
        raise ValueError("Different action evidence")
    entry=inputs(body)
    with np.load(data/"evidence.npz") as pack:
        votes=marks([pack[k] for k in ACTIONS])
        chosen=(votes[:,np.arange(32)%4!=2].sum(1)>=3).all(0)
        if not np.all(pack["roles"][chosen]=="Wooden frame"):raise ValueError("Unexpected part")
        ref=pack["indices"][chosen]
        points=pack["xyz"][chosen]
    seq,track,scores,path=load_export(row,unit)
    scale=seq.orbit.meters_per_pixel
    v=read_mesh(path.parent/"walk.glb")[0]/scale
    x,f,uv,tex,_=track
    with np.load(path.parent/"standing.npz") as pack:labels=pack["roles"]
    with np.load(path.parent/"correction.npz") as pack:base=pack["base"]
    gap,order=cKDTree(base).query(v)
    frame=labels[order]=="Frame"
    if gap.max()>.0004 or cKDTree(v[frame]).query(points)[0].max()>.0004:
        raise ValueError("Incompatible assembly")
    delta=np.zeros_like(v)
    choices=[]
    if name=="chariot_archer":
        change,report=search(entry,ref,2)
        choices.append(report)
        # Taper around the affected part and the mirrored section.
        anchors=np.vstack((points,points*[-1.,1.,1.]))
        length=cKDTree(anchors).query(v)[0]
        weights=(1.-(length/13.)**2).clip(0,1)**2*frame
        delta[:,0]=-np.sign(v[:,0])*weights*change[0]
        delta[:,2]=weights*change[1]
    else:
        for rear in (False,True):
            subset=(points[:,1]>80.)==rear
            if not subset.any():continue
            change,report=search(entry,ref[subset],int(rear),protect=rear)
            choices.append(report)
            mask=(cKDTree(points[subset]).query(v)[0]<.0004)&frame
            delta[mask,1]=-change[0]
            delta[mask,2]=change[1]
    active=np.any(delta,axis=1)
    if np.max(np.ptp(x[:,active],axis=0),initial=0.)>.00001:raise ValueError("Moving frame")
    print(name,"frame trials",[(c["offset"],np.round(np.mean(c["initial"],0),4),np.round(np.mean(c["final"],0),4)) for c in choices],flush=True)
    pos=x/scale+delta
    o=seq.orbit
    new=[]
    for d in range(32):
        projected=pos@o.basis(d,30).T
        projected[:,:,:2]+=o.anchor
        new.append([similarity(seq.frame(d,i),render(lib,p,f,uv,tex,o.canvas_size)) for i,p in enumerate(projected)])
    diff=np.array(new)-scores[:,:,[0,2]]
    def summary(q):
        return dict(iou=float(q[:,:,0].mean()),rgb=float(q[:,:,1].mean()),better=int((q[:,:,0]>0).sum()),
                    worse=int((q[:,:,0]<0).sum()),lowest=float(q[:,:,0].min()),n=int(q[:,:,0].size))
    info=dict(model=sha(path),source=sha(data/"evidence.json"),choices=choices,
              total=summary(diff),held=summary(diff[2::4]),vertices=int(active.sum()))
    dest.mkdir(parents=True,exist_ok=False)
    np.savez(dest/"candidate.npz",difference=diff,change=delta)
    save(dest/"trial.json",info)
    print(name,info["total"],info["held"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("baseline")
    parser.add_argument("actions")
    parser.add_argument("evidence")
    parser.add_argument("output")
    parser.add_argument("names",nargs="+",choices=tuple(UNITS))
    args=parser.parse_args()
    throttle(2)
    units=discover(ASSETS)
    rows={r[0]:r for r in entries(args.baseline)[1]}
    lib=native(ROOT)
    for name in args.names:
        test(lib,units[name],rows[name],args.actions,args.evidence,args.output)