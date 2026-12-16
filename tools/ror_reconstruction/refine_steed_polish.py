"""Tighten the weak projections without moving the seam or the leg anchors."""
import argparse
from shutil import copyfile

import numpy as np
import torch

from night_worker import save,sha
from refine_action_bundle import checked
from refine_cart_views import Kernels,light,gpu
from refine_guard_correct import triangle_ratios
from refine_passenger_fit import check,prove,secure
from refine_rim_fit import read
from refine_source import output_folder
from refine_steed_forehead import Forehead
from refine_steed_join import speed


def coverage(a,points,times):
    n=a.n
    t=len(times)
    pixels=torch.empty((t,32,n,3),device="cuda")
    z=a.fixed[times]
    a.k.call("project",n,32,t,points.contiguous(),a.cams,pixels,n)
    a.k.call("depth",len(a.faces),32,t,pixels,a.faces,z,n,len(a.faces),a.s)
    count=((z!=0)^a.truth[times]).sum((2,3),dtype=torch.float32)
    return pixels,z,count


def proposals(a,d,t,view,slot,live,budget,salt):
    p=a.pose(d)[t:t+1]
    uv,z,_=coverage(a,p,[t])
    direction=torch.zeros_like(p)
    pressure=torch.zeros((1,32),device=p.device)
    pressure[0,view]=1.
    a.k.call("contour_priority",len(a.edges),32,1,uv,a.edges,a.cams,z,a.sdf[t:t+1],direction,
             a.n,len(a.edges),a.s,[1.32,.96,2.4][salt%3],3.72,pressure)
    g=(a.rot[t].transpose(-1,-2)@direction[0,:,:,None])[...,0]
    norms=g.norm(dim=1)
    ids=(norms*live).topk(24).indices
    ids=ids[(norms[ids]>.0001)&(live[ids]>0)]
    if not len(ids):return
    vec=g[ids]/norms[ids,None]
    for width in (1,4,24):
        for size in ([.025,.062,.1] if salt%2==0 else [.012,.046,.082]):
            count=(len(ids)+width-1)//width
            x=d[slot:slot+1].repeat(count,1,1)
            row=torch.arange(len(ids),device=p.device)//width
            x[row,ids]-=size*vec
            scale=(budget[0,ids]/x[row,ids].norm(dim=1,keepdim=True).clamp_min(.0001)).clamp_max(1.)
            x[row,ids]*=scale
            yield x


def verify(a,d):
    f=a.faces.long()
    e=a.edges[:,:2].long()
    before=torch.cat([a.prev,a.orig])
    r,l=triangle_ratios(before,torch.cat([a.prev+d,a.pose(d)]),f,e)
    return r.min()>.56 and l.min()>.77 and l.max()<1.23 and a.contacts(d) is None


@torch.no_grad()
def optimize(a,live,budget,prior):
    d=torch.zeros_like(a.prev)
    _,_,base=coverage(a,a.orig,list(range(45)))
    risk=gpu(prior)
    # Use the measured change after import to identify weak projections.
    # Require a full extra pixel when correcting a marginally worse view.
    residual=risk.clone()
    print("losses",int((risk>0).sum()),flush=True)
    for it in range(5):
        cases=torch.nonzero(residual>0).cpu().tolist()
        if not cases:break
        for t,view in cases:
            if residual[t,view]<=0:continue
            slot=a.w[t].argmax().item()
            touched=torch.where(a.w[:,slot]>0)[0]
            m=len(touched)
            candidates=list(proposals(a,d,t,view,slot,live,budget,it))
            if not candidates:continue
            candidates=torch.cat(candidates)
            p=a.pose(d)[touched]
            # One spline coefficient affects only a few phases at the seam.
            found=[]
            losses=[]
            for x in candidates.split(12):
                step=(x-d[slot])[:,None]*a.w[touched,slot,None,None]
                delta=(a.rot[touched][None]@step[...,None])[...,0]
                _,_,counts=coverage(a,(p[None]+delta).flatten(0,1),touched.repeat(len(x)))
                trial=counts.reshape(len(x),m,32)-base[touched]+risk[touched]
                bad=(trial>0)&(residual[touched]<=0)
                impact=trial[:,torch.where(touched==t)[0][0],view]
                best=(~bad.any((1,2)))&(impact<residual[t,view])&(trial.clamp_min(0.).sum((1,2))<residual[touched].clamp_min(0.).sum())
                found.append(trial)
                losses.append(torch.where(best,100*impact.clamp_min(-1.)+trial.sum((1,2))+.4*(trial==0).sum((1,2)),float('inf')))
            losses=torch.cat(losses)
            for i in torch.argsort(losses).cpu().tolist():
                if not torch.isfinite(losses[i]):break
                alt=d.clone()
                alt[slot]=candidates[i]
                if not verify(a,alt):continue
                d=alt
                residual[touched]=torch.cat(found)[i]
                break
        print("pass",it,int((residual>0).sum()),float(residual.max()),float(-residual.mean()),flush=True)
    return d


def run(k,src,dest,model,report):
    rec=checked(src,"result.json")
    parent=output_folder(rec["parent"],src.name)
    if sha(parent/"result.json")!=rec["source"]:raise ValueError("Check prior rig")
    pack,f,tag,sk=read(src)
    a=Forehead(k,src,pack,f,tag,sk,read(parent))
    strength=a.strength
    strength[rec["tip"]]=0.
    strength[np.unique(rec["bridge"])]=0.
    strength=gpu(strength[a.mask])
    live=(strength>0).int()
    budget=.105*strength[None,:,None]
    audit=checked(report,"audit.json")
    if (audit["source"]!=sha(model/"actors.json") or
            checked(model,"actors.json")["source"]!=sha(src/"result.json")):raise ValueError("Check probe")
    scores=np.load(report/"scores.npz")["values"]
    shift=(scores[:,:,0,0]-scores[:,:,1,0]).T
    # Approximate pixel-equivalent weights for proposal ranking only.
    # The acceptance report uses exact masks from the new Blender import.
    risk=np.rint(shift*32000.)
    risk[(shift>0)&(risk==0)]=1.
    measured=a.orig
    a.orig=gpu(np.load(model/"blender.npy")[:,a.mask])
    d=optimize(a,live,budget,risk)
    a.orig=measured
    for it in range(7):
        d,budget=secure(a,d,live,budget,initial=60)
        result=check(a,d)
        print(src.name,result,flush=True)
        p=pack["points"].copy()
        p[:,a.mask]=a.pose(d).cpu().numpy()
        q=pack["shape"].copy()
        q[:,a.mask]+=d.cpu().numpy()
        changed=dict(pack,shape=q,points=p)
        proof,bad=prove(k,changed,f,sk,.015)
        if bad is None:break
        affected=bad[a.mask[bad]]
        if not len(affected):raise ValueError("Contact beyond selected region")
        budget[:,a.invert[gpu(affected,torch.long)]]=0.
    else:raise ValueError("Persistent contact")
    if result["gain"]<=0 or result["acc"]>.23 or result["area"]<.495:
        raise ValueError("Check contour refinement")
    after=speed(p,rec["tip"])
    print(src.name,after,flush=True)
    dest.mkdir(exist_ok=False,parents=True)
    for name in ("skin.npz","surface.npz","standing.npz"):copyfile(src/name,dest/name)
    np.savez(dest/"correction.npz",**changed)
    record=dict(rec,probe=sha(report/"audit.json"),proof=proof,refined=sha(src/"result.json"),final=result,after=after,
                files={p.name:sha(p) for p in dest.iterdir()})
    save(dest/"result.json",record)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("dest")
    parser.add_argument("model")
    parser.add_argument("report")
    parser.add_argument("names",nargs="+",choices=["chariot","chariot_archer"])
    args=parser.parse_args()
    light()
    k=Kernels()
    for unit in args.names:run(k,*(output_folder(name,unit) for name in (args.source,args.dest,args.model,args.report)))