"""Preserve both hindlimbs against the cavalry reference throughout a silhouette fit."""
import argparse

import numpy as np
import torch

from night_worker import save,sha
from refine_action_bundle import checked
from refine_cart_views import Kernels,light,gpu
from refine_correct import corrections
from refine_guard_correct import soften
from refine_haunch import resample,fit_rear
from refine_passenger_fit import Passenger,check,focus,reach,secure,smooth_time
from refine_rim_fit import read
from refine_silhouette_fit import bound
from refine_source import output_folder,discover,ASSETS,PixelCentre


def groups(sk,count):
    idx=sk.ids[-count:][np.arange(count),np.argmax(sk.weights[-count:],axis=1)]
    roles=np.array([sk.names[i].split('.')[0] for i in idx])
    take=np.isin(roles,("Upper","Lower","Pastern","Hoof"))
    names=[t+"."+side for side in ("HL","HR") for t in ("Hoof","Pastern","Lower")]
    weights=np.stack([[sk.names[i]==t for i in idx] for t in names]).astype(np.float32)
    if not (weights.sum(1)>0).all():raise ValueError("Missing legs")
    return names,take,weights


@torch.no_grad()
def anchor(k,src,bridge,donor,proposal,out,cap):
    info=checked(bridge,"result.json")
    checked(src,"result.json")
    checked(donor,"result.json")
    if info["reference"]!=sha(donor/"result.json"):raise ValueError("Cavalry reference drift")
    name=src.name
    seq=PixelCentre(discover(ASSETS)[name])
    pack,f,tag,sk=read(src)
    a=Passenger(k,src,seq,pack,f,tag,sk,horse=True)
    d=gpu(np.load(proposal/"delta.npy"))
    live=reach(a,seq)
    budget=cap*live[None,:,None]
    j=np.load(bridge/"bridge.npz")["b"]
    goal=resample(donor)[:,j]
    target=gpu(fit_rear(goal.copy()))
    dist=target-a.orig[:,-len(j):]
    names,take,weights=groups(sk,len(j))
    group=gpu(weights)
    def measure(t):
        err=(target-a.pose(t)[:,-len(j):]).norm(dim=2).mean(0)
        return (group@err)/group.sum(1)
    prior=measure(d*0)
    print("prior",prior,"proposal",measure(d),flush=True)
    omit=torch.zeros(a.n,dtype=torch.bool,device=d.device)
    omit[-len(j):]=gpu(take,torch.bool)
    fade=1.-soften(a.faces.long(),omit,4)
    pull=torch.zeros_like(a.orig)
    pull[:,-len(j):]=dist
    push=corrections(a.proj,(a.rot.transpose(-1,-2)@pull[...,None])[...,0])
    push=bound(push,budget)
    # A small motion correction towards the mounted horse, faded over the
    # edge of the joint group. Compare each side independently.
    grip=fade[None,:,None]
    t=d*(1.-.72*grip)+push*.225*grip
    t,_=secure(a,smooth_time(a,t,budget,14),(live>0).int(),budget,initial=72)
    if check(a,t)["worst"]<2:
        t=focus(a,t,(live>0).int(),budget,26)
    s=check(a,t)
    after=measure(t)
    print("relative to donor",names,prior.tolist(),after.tolist(),s,flush=True)
    if s["worst"]<1 or (after>=prior).any() or s["acc"]>.6:raise ValueError("Check gait fidelity")
    out.mkdir(exist_ok=False,parents=True)
    np.save(out/"delta.npy",t.cpu().numpy())
    save(out/"anchor.json",dict(source=sha(src/"result.json"),reference=info["reference"],
          candidate=sha(proposal/"delta.npy"),names=names,before=prior.tolist(),after=after.tolist(),
          files={"delta.npy":sha(out/"delta.npy")}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("source","bridge","donor","proposal","dest"):parser.add_argument(arg)
    parser.add_argument("--cap",type=float,default=3.1)
    args=parser.parse_args()
    light()
    animal=output_folder(args.donor,"heavy_cavalry")
    def base(label):return output_folder(label,"chariot_archer")
    anchor(Kernels(),base(args.source),base(args.bridge),animal,base(args.proposal),base(args.dest),args.cap)