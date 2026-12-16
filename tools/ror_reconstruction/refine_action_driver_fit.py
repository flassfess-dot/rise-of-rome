"""Constrain an accepted driver trajectory by the already verified full walk."""
import argparse
import time
import numpy as np
import torch

from night_worker import save,sha
from refine_asset_diagnose import entries
from refine_cart_views import light
from refine_contours import Silhouettes,gpu
from refine_correct import corrections,poses
from refine_fit import Skin
from refine_guard_correct import guard,soften
from refine_impact import sweep,windows
from refine_polish import load_surface
from refine_source import ASSETS,discover,output_folder
from refine_subframe import affine
from refine_silhouette_fit import bound,editable,inputs,length,metric,read
from refine_action_driver_check import posed
from refine_pixels import changed


@torch.no_grad()
def guide(model,mesh,skin,pack,live,data,cap,steps):
    v=mesh.vertices
    xyz=pack['points']
    A=affine(skin,1).contiguous()
    x=gpu(v)
    B=(A[...,:3]@x[None,:,:,None])[...,0]+A[...,3]
    w=gpu(pack["weights"])
    start=gpu(pack["shape"])
    # Fade to the old motion at the waist. Protect all lower controls.
    mask=np.clip((v[:,2]-122.)/21.,0,1)*live
    mask=mask**2*(3.-2.*mask)
    target=np.array([posed(xyz[0],np.array(row),data["pivot"]) for row in data["actions"]["walk"]["rows"]])
    d=target-xyz
    wish=gpu((d-.85*d.mean(0))*mask[None,:,None])
    proj=(w.T@w+.085*torch.eye(len(start),device=w.device)).inverse()@w.T
    fn=lambda q:poses(A,B,w,q).contiguous()
    ref=fn(start)
    if np.max(abs(ref.cpu().numpy()-xyz))>=.001:raise ValueError("Invalid reference motion")
    def transform(d):
        return corrections(proj,(A[...,:3].transpose(-1,-2)@d[...,None])[...,0])
    delta=transform(wish)
    edge=gpu(live,torch.int32)
    # Restrict the measured trajectory to controls which do not introduce new
    # silhouette errors in any view, including neighbouring keyframes influenced by a shared control.
    wanted=bound(delta,cap)
    limit=torch.maximum(length(start),torch.tensor(.965,device=x.device))
    def constrain(q):
        return start+bound(bound(q,limit)-start,float(cap))
    trial=constrain(start+wanted)
    before=model.forces(ref,per_view=True)[1]
    history=[]
    def report(step,q):
        from refine_contact import detect
        p=fn(q)
        err=length(p-ref-wish)[:,live].mean()
        contacts=detect(model.k,p,model.faces)
        _,scores=model.forces(p,per_view=True)
        a=(scores-before)*100.
        row=dict(step=step,error=float(err),mean=float(scores.mean()),gain=float(a.mean()),
                 minimum=float(a.min()),better=int((a>0).sum()),worse=int((a<0).sum()),hits=len(contacts))
        history.append(row)
        print(row,flush=True)
    in_use=(w.T>0).float()
    def rollback(q):
        tags=changed(model,ref,fn(q))
        bad=in_use@(tags>=2).float()
        return torch.where((bad>0)[:,:,None],start,q)
    report("source",start)
    report("raw",trial)
    for i in range(steps):
        p=fn(trial)
        grad=metric(model,x,x+start,x+trial,edge,True,.016)
        step=metric(model,B,ref,p,edge,False)
        h=p-B
        ac=h.roll(-1,0)+h.roll(1,0)-2*h
        step+=.4*(ac-bound(ac,.57))
        trial=constrain(trial+bound(grad+transform(step),.07)*edge[None,:,None])
        trial=rollback(trial)
        if i%10==0:report(i,trial)
    for _ in range(6):trial=rollback(trial)
    report("result",trial)
    return trial.cpu().numpy(),live,history


def fit(baseline,batch,driver,out):
    t0=time.monotonic()
    name="chariot_archer"
    unit=discover(ASSETS)[name]
    row=next(r for r in entries(baseline)[1] if r[0]==name)
    src,seq,cart=inputs(row,unit)
    root=next(r for r in entries(batch)[1] if r[0]==name)
    base=output_folder(root[1],name)
    dest=output_folder(out,name)
    folder=output_folder(driver,name)
    if dest.exists():raise FileExistsError(dest)
    info=read(base/"result.json")
    data=read(folder/"driver.json")
    check=read(folder/"motion.json")
    if (not cart or data.get("region","upper")!="upper" or info["source"]!=row[-1] or data["source"]!=root[-1]
            or info["files"]["assembly.glb"]!=root[-1] or data["actions"]["walk"]["accepted"]!=seq.period
            or check["source"]!=sha(folder/"driver.json")
            or any(sha(base/f)!=v for f,v in info["files"].items())):
        raise ValueError("Check registration, trajectory and reference edition")
    scale=seq.orbit.meters_per_pixel
    mesh=load_surface(src,scale)
    skin=Skin.load(src/"skin.npz")
    with np.load(base/"correction.npz") as p:pack=dict(p)
    with np.load(base/"standing.npz") as p:tags=p["roles"]
    with np.load(src/"correction.npz") as p:
        parent=p["points"]
        live=editable(p["base"],parent,p["shape"],tags)&(tags=="Driver")
    model=Silhouettes(seq,30,mesh)
    cap,steps=.38,26
    q,live,history=guide(model,mesh,skin,pack,live,data,cap,steps)
    torch.cuda.empty_cache()
    ref=gpu(pack["points"])
    scores=model.forces(ref,per_view=True)[1]
    # The metric guard can expose one of the previously hidden surfaces again.
    # Withdraw just those controls and their neighbours, then verify every pose anew.
    for attempt in range(6):
        safe,xyz,checks=guard(mesh,skin,q,print,reference=pack["shape"],gradual=True,pinned=~live)
        if not np.array_equal(pack["shape"][:,~live],safe[:,~live]):raise ValueError("Protected regions changed")
        test=gpu(xyz)
        diff=model.forces(test,per_view=True)[1]-scores
        if not torch.any(diff<0):break
        affected=((changed(model,ref,test)>=2)&(diff<0).any(1,keepdim=True)).any(0)
        if not affected.any():raise ValueError("Missing surface correspondence")
        fade=soften(model.faces.long(),affected,4+attempt).cpu().numpy()
        print("Withdrawing",int(affected.sum()),"vertices",flush=True)
        q=pack["shape"]+(safe-pack["shape"])*fade[None,:,None]
        live[affected.cpu().numpy()]=False
    result=dict(better=int((diff>0).sum()),worse=int((diff<0).sum()),iou=float(diff.mean()),
                displacement=float(np.linalg.norm(xyz-pack["points"],axis=2).max()))
    print("Final estimate",result,flush=True)
    if result["worse"] or not result["better"] or result["displacement"]>cap+.0002:
        raise ValueError("Recheck silhouettes and motion limits")
    meta=read(src/"corrective.json")
    contacts=(meta.get("interval") or meta.get("coverage") or {}).get("times",[])
    times=windows(np.array(contacts)[:,None],seq.period) if contacts else []
    torch.cuda.empty_cache()
    if len(sweep(model.k,mesh,skin,safe,128)) or (len(times) and len(sweep(model.k,mesh,skin,safe,1024,times=times))):
        raise ValueError("Check intermediate positions")
    maximum=float(np.linalg.norm(xyz-parent,axis=2).max())
    if maximum>.48+cap+.0002:raise ValueError("Excessive net shift")
    dest.mkdir(parents=True,exist_ok=False)
    np.savez(dest/"correction.npz",base=mesh.vertices,shape=safe,weights=pack["weights"],points=xyz,scale=scale)
    proof=dict(source=row[-1],rig=src.parent.name,original=sha(src/"walk.glb"),driver=sha(folder/"driver.json"),
               registered=root[-1],motion=sha(folder/"motion.json"),increment=result,history=history,
               correction=sha(dest/"correction.npz"),steps=steps,cap=.48+cap,constant=False,
               checks=checks,samples=128*seq.period,local=len(times),protected=int((~live).sum()),
               maximum=maximum,seconds=time.monotonic()-t0)
    save(dest/"fit.json",proof)
    print("Verified",maximum,len(times),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("baseline")
    parser.add_argument("batch")
    parser.add_argument("driver")
    parser.add_argument("output")
    args=parser.parse_args()
    light()
    fit(args.baseline,args.batch,args.driver,args.output)