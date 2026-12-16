"""Audit hidden colours against unused projections of the outer pair, using GLB reimports."""
import argparse
import numpy as np

from night_hull import render
from night_worker import save,sha,throttle
from refine_action_bundle import checked
from refine_rim_audit import inputs
from refine_source import output_folder,discover,ASSETS,PixelCentre


def align(seq,donor,d):
    if d not in (0,1,2,3,13,14,15,16,17,18,19,29,30,31):
        raise ValueError("Check flank angle")
    sign=1 if 12<d<21 else -1
    basis=donor.orbit.basis(d,30)
    shift=np.array(donor.orbit.anchor)-seq.orbit.anchor+(basis@np.array([48.*sign,0.,0.]))[:2]
    return np.rint(shift).astype(int)


def mask(stage,labels,d):
    # Evaluate the near pole only. The opposite one can project on the back.
    x,y,z=stage.positions[0].T
    sign=1 if 12<d<21 else -1
    ids,tri,uv,image=stage.actors["chariot"]
    p=ids[tri]
    keep=(labels[p]=="Shaft").all(1)&(sign*x[p].mean(1)>0.)&(y[p].mean(1)>-109.)&(y[p].mean(1)<-20.)
    if not keep.any():raise ValueError("Missing shafts")
    return ids,tri[keep],uv,image


def errors(ref,org,after,screen):
    blue=ref[:,:,2].astype(float)>ref[:,:,0].astype(float)*1.6+10.
    # Require visibility in both imports. Use the same pixel addresses.
    valid=(screen[:,:,3]>127)&(ref[:,:,3]>250)&(org[:,:,3]>127)&(after[:,:,3]>127)
    colour=ref[:,:,:3][valid].astype(float)
    bucket=blue[valid]
    values=np.stack([abs(x[:,:,:3][valid].astype(float)-colour).mean(1) for x in (org,after)],1)
    return [[int(use.sum()),*values[use].sum(0)] for use in (bucket,~bucket)]


def measure(model,dest):
    record=checked(model,"actors.json")
    before,after=inputs(model)
    seq=after.seq
    pair=PixelCentre(discover(ASSETS)["scythed_chariot"])
    labels=np.load(output_folder(record["rig"],model.name)/"standing.npz")["roles"]
    angles=[1,3,13,15,17,18,19,29,30,31]
    scores=[]
    for d in angles:
        ids,tri,uv,image=mask(before,labels,d)
        start=before.projected(d)
        finish=after.projected(d)
        u,v=np.rint(seq.orbit.anchor+(seq.orbit.basis(d,30)@np.array([0.,-68.,98.]))[:2]).astype(int)
        x,y=u-90,v-90
        dx,dy=align(seq,pair,d)
        ox=x+dx
        oy=y+dy
        crop=(ox,oy,ox+180,oy+180)
        rows=[]
        for t in range(45):
            ref=np.asarray(pair.frame(d,t).crop(crop))
            p=start[t]-[x,y,0.]
            q=finish[t]-[x,y,0.]
            pole=render(before.lib,p[ids],tri,uv,image,180)
            left=before.draw(p,1,180)
            right=after.draw(q,1,180)
            rows.append(errors(ref,left,right,pole))
        scores.append(rows)
    scores=np.asarray(scores)
    count=scores[:,:,:,0]
    change=scores[:,:,:,1]-scores[:,:,:,2]
    sums=scores.sum((0,1))
    mean=sums[:,1:]/sums[:,:1]
    result=dict(angles=angles,cloth=mean[0].tolist(),coat=mean[1].tolist(),
                pixels=count.sum((0,1)).astype(int).tolist(),
                weighted=(sums[:,1:].sum(0)/sums[:,0].sum()).tolist(),
                better=int((change.sum(2)>0).sum()),frames=len(angles)*45)
    print(model.name,result,flush=True)
    dest.mkdir(exist_ok=False,parents=True)
    np.save(dest/"sides.npy",scores)
    save(dest/"flank.json",dict(source=sha(model/"actors.json"),donor=sha(pair.unit.sheet),
         **result,files={"sides.npy":sha(dest/"sides.npy")}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("dest")
    parser.add_argument("names",nargs="+",choices=["chariot","chariot_archer"])
    args=parser.parse_args()
    throttle(2)
    for n in args.names:measure(output_folder(args.model,n),output_folder(args.dest,n))