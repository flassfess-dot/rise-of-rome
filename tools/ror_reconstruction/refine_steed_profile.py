"""Restrict a gait correction only where the two profile views lose lower-body detail."""
import argparse

import numpy as np
import torch

from night_worker import save,sha
from refine_action_bundle import checked
from refine_cart_views import Kernels,light,gpu
from refine_correct import corrections
from refine_passenger_fit import Passenger,reach,check,secure,smooth_time
from refine_rim_fit import read
from refine_source import output_folder,discover,ASSETS,PixelCentre


def rows(a,seq):
    lo=np.rint(np.array(seq.orbit.anchor)[1]-a.cams[:,1,3].cpu().numpy()).astype(int)
    cuts=np.empty((45,32),int)
    for t in range(45):
        for d in range(32):
            im,_,y=seq.images[seq.index[d,t]]
            top,bottom=np.flatnonzero(np.asarray(im.getchannel('A')).max(1)>127)[[0,-1]]
            first=int(seq.orbit.anchor[1]+.5)-y+int(top)
            cuts[t,d]=round(first+(int(bottom)-int(top))*2/3)-lo[d]
    return (torch.arange(a.s,device=a.v.device)[None,None,:,None]>=gpu(cuts,torch.long)[:,:,None,None])


@torch.no_grad()
def improve(a,seq,d,cap):
    lower=rows(a,seq)
    active=reach(a,seq)
    budget=active[None,:,None]*cap
    live=(active>0).int()
    angles=torch.tensor([0,16],device=a.v.device)
    uv,z=a.raster(a.orig)
    initial=z[:,angles].contiguous()
    uv=uv[:,angles].contiguous()
    del z
    ref=a.truth[:,angles]
    sdf=a.sdf[:,angles].contiguous()
    area=lower[:,angles]
    correct=((initial!=0)==ref)&area
    def cost(z):
        return (((z!=0)^ref)&area).sum((2,3),dtype=torch.float32)
    baseline=cost(initial)
    def score(d):
        q,depth=a.raster(a.pose(d))
        gap=(((depth!=0)^a.truth)&lower).sum()
        return q[:,angles].contiguous(),depth[:,angles].contiguous(),gap
    _,_,low=score(d*0)
    q,depth,bottom=score(d)
    current=(cost(depth)-baseline).mean()
    print("start",current.item(),"bottom",float(bottom-low)/1440,flush=True)
    for it in range(3):
        tags=torch.zeros((len(a.orig),a.n),dtype=torch.int32,device=d.device)
        for i,(xy,src,dst) in enumerate(((uv,initial,depth),(q,depth,initial))):
            a.k.call("coverage_changes",len(a.faces),2,len(a.orig),xy,a.faces,src*correct,dst,sdf,tags,a.n,len(a.faces),a.s,i)
        bad=tags>=2
        print("problem vertices front, rear",int(bad[:,a.v[:,1]<-90].sum()),int(bad[:,a.v[:,1]>=-90].sum()),flush=True)
        if not bad.any():break
        wt=corrections(a.w.T,bad.float()[:,:,None].expand(-1,-1,3))
        strength=(wt*1.6).clamp(0,1)
        orig=d.clone()
        for frac in (.045,.15,.28,.45,.75):
            t=orig*(1.-frac*strength)
            t,_=secure(a,smooth_time(a,t,budget,10),live,budget,initial=52)
            other,dst,lo=score(t)
            diff=(cost(dst)-baseline).mean()
            s=check(a,t)
            print(it,frac,diff.item(),float(lo-low)/1440,s["gain"],s["worst"],s["acc"],flush=True)
            if s["worst"]<2 or s["gain"]<31. or s["acc"]>.6 or lo>=low:continue
            if diff<current:
                current=diff
                q,depth,d=other,dst,t
        if torch.equal(orig,d) or current<-.5:break
    return d if current<-.12 else None



def profile(src,prev,out,cap):
    checked(src,"result.json")
    info=checked(prev,"result.json")
    if info["source"]!=sha(src/"result.json") or not info.get("horse"):raise ValueError("Check prior rig")
    seq=PixelCentre(discover(ASSETS)[src.name])
    pack,f,tag,sk=read(src)
    a=Passenger(Kernels(),src,seq,pack,f,tag,sk,horse=True)
    mask=a.mask
    d=gpu(np.load(prev/"correction.npz")["shape"][:,mask]-pack["shape"][:,mask])
    t=improve(a,seq,d,cap)
    if t is None:raise ValueError("Check the two profiles")
    out.mkdir(exist_ok=False,parents=True)
    np.save(out/"delta.npy",t.cpu().numpy())
    save(out/"profile.json",dict(source=sha(src/"result.json"),rig=sha(prev/"result.json"),
         result=check(a,t),files={"delta.npy":sha(out/"delta.npy")}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("rig")
    parser.add_argument("dest")
    parser.add_argument("--cap",type=float,default=3.1)
    args=parser.parse_args()
    light()
    profile(*(output_folder(path,"chariot_archer") for path in (args.source,args.rig,args.dest)),args.cap)