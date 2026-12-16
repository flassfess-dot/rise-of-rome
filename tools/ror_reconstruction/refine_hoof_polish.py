"""Preserve the newly fitted leg and check all cameras against the previous assembly."""
import argparse
import shutil
import time
import numpy as np
import torch

from night_worker import save,sha
from refine_cart_views import light,gpu
from refine_contact import detect
from refine_fit import Skin
from refine_hoof_glb import LIMB
from refine_pitch_fit import evaluate
from refine_polish import load_surface
from refine_silhouette_fit import read,optimize
from refine_source import discover,ASSETS,PixelCentre,output_folder
from refine_subframe import affine
from refine_tail_polish import guard_motion


@torch.no_grad()
def isolated(seq,mesh,skin,start,weights,edit,reference,contacts,log):
    """For the remaining outlier, change a single spline control in a small group of vertices."""
    from refine_contours import Silhouettes
    model=Silhouettes(seq,30,mesh)
    q=gpu(start)
    a=affine(skin,1)
    w=gpu(weights)
    v=gpu(mesh.vertices)
    p=evaluate(a,v,w,q)
    ref=gpu(reference)
    _,scores=model.forces(p,per_view=True)
    t,d=map(int,np.unravel_index(int((scores-ref).argmin()),reference.shape))
    index=int(w[t].argmax())
    affected=w[:,index]>0.
    use=gpu(edit,torch.bool)
    if int((scores<ref).sum())!=1:raise ValueError("Expected one remaining outlier")
    log("isolated",t+1,d,index)
    best=None
    for fine in (4.,2.,.6):
        g,_=model.forces(p,limit=1.,fine=fine,indices=[d])
        local=(a[t,:,:,:3].transpose(1,2)@g[t,:,:,None])[...,0]
        local[~use]=0.
        direction=local/local.norm(dim=1,keepdim=True).clamp_min(.005)
        strongest=local.norm(dim=1).topk(64).indices
        def proposals():
            for width in (64,8,2,1):
                for block in strongest.split(width):
                    for step in (.006,.017,.041,.086,.14,-.013,-.064):
                        yield block,step
        lag=a[t:t+1]
        cam=model.cams[d:d+1]
        sdf=model.sdf[t:t+1,d:d+1]
        for block,radius in proposals():
            x=q.clone()
            x[index,block]-=radius*direction[block]
            z=evaluate(lag,v,w[t:t+1],x)
            _,match=model._slice(z,1.,cam,sdf,4.)
            if float(match)<float(ref[t,d]):continue
            y=evaluate(a[affected],v,w[affected],x)
            _,changed=model._slice(y,1.,model.cams,model.sdf[affected],4.)
            diff=changed-ref[affected]
            if float(diff.min())<0 or len(contacts(model.k,y,model.faces)):continue
            log("found",radius,fine,float(diff.min()),block.tolist())
            best=x
            break
        if best is not None:break
    if best is None:raise ValueError("No suitable local displacement")
    note=dict(view=d,phase=t+1,slot=index,step=radius,fine=fine,vertices=block.tolist())
    return best.cpu().numpy(),[note],0,model.k


def finish(src,patch,dest,seq,steps,previous=None,local=False,restore=None):
    begin=time.monotonic()
    def log(*a):print(seq.unit.name,round(time.monotonic()-begin,1),*a,flush=True)
    evidence=read(patch/"fit.json")
    record=read(src/"result.json")
    if (evidence["source"]!=sha(src/"result.json") or evidence["walk"]!=sha(seq.unit.sheet)
            or any(sha(patch/f)!=h for f,h in evidence["files"].items())):
        raise ValueError("Check source")
    mesh=load_surface(output_folder(record["rig"],src.name),seq.orbit.meters_per_pixel)
    skin=Skin.load(patch/"skin.npz")
    dest.mkdir(exist_ok=False,parents=True)
    for folder,file in [(src,"pitch.npz"),(patch,"skin.npz")]:
        shutil.copyfile(folder/file,dest/file)
    if previous is not None:
        check=read(previous/"fit.json")
        if check["patch"]!=sha(patch/"fit.json") or any(sha(previous/f)!=h for f,h in check["files"].items()):
            raise ValueError("Stale preceding solve")
    folder=patch if previous is None else previous
    with np.load(folder/"correction.npz") as data:pack=dict(data)
    start=pack["shape"]
    fixed=np.load(patch/"patch.npz")["edit"]
    tags=np.load(src/"standing.npz")["roles"]
    x,y,z=mesh.vertices.T
    edit=(tags=="Horse")&~fixed&((y<-39.)|(z<38.))
    if previous is not None:
        # Exclude foot mounts as well as both sides of the very close pairs.
        edit|=(tags=="Driver")&(z>128.)
        from refine_contours import Kernels
        pairs=detect(Kernels(),gpu(pack["points"]),gpu(mesh.faces,torch.int32)).cpu().numpy()
        edit[np.unique(mesh.faces[pairs[:,1:]])]=False
    # Filter pairs on wholly frozen surfaces only during the gradient pass.
    # The independent 128x sweep and Blender checks still examine the entire unit.
    movable=gpu(edit[mesh.faces].any(1),torch.bool)
    def contacts(k,p,f):
        pairs=detect(k,p,f)
        return pairs[movable[pairs[:,1:]].any(1)]
    reference=np.array(read(src/"scores.json")["values"])[:,:,1,0].T
    cap,margin=(.415,.00049) if previous is None else (.205,.00062)
    if previous is not None and check.get("previous"):
        cap,margin=.108,.00034
    if restore:
        if local or previous is None:raise ValueError("Restore a previous solve independently")
        from refine_guard_correct import soften
        phase,fraction,*indices=restore
        if any(not float(n).is_integer() for n in (phase,*indices)):
            raise ValueError("Phase and vertex indices must be integers")
        phase=int(phase)-1
        indices=np.array(indices,dtype=int)
        if not (0<=phase<len(reference) and 0.<fraction<=1. and len(indices)
                and indices.min()>=0 and indices.max()<len(edit) and edit[indices].all()):
            raise ValueError("Check phase, fraction and movable vertices")
        mark=np.zeros(len(edit),bool)
        mark[indices]=True
        falloff=1.-soften(gpu(mesh.faces,torch.long),gpu(mark,torch.bool),4).cpu().numpy()
        controls=pack["weights"][phase]>0.
        with np.load(src/"correction.npz") as data:prior=data["shape"]
        proposed=start.copy()
        proposed[controls]+=fraction*falloff[None,:,None]*(prior[controls]-start[controls])
        history=[dict(phase=phase+1,restore=float(fraction),vertices=indices.tolist())]
        best,k=0,Kernels()
    elif local:
        proposed,history,best,k=isolated(seq,mesh,skin,start,pack["weights"],edit,reference,contacts,log)
    else:
        proposed,history,best,k=optimize(seq,mesh,skin,start,pack["weights"],pack["points"],edit,
            steps,cap,log,margin=margin,detector=contacts,target_scores=reference)
    proposed[:,~edit]=start[:,~edit]
    torch.cuda.empty_cache()
    final,metric,times,proof=guard_motion(mesh,skin,start,proposed,k,edit,log)
    if restore:
        dense_times=(128*phase+np.arange(-10,11))%(128*len(reference))
        times=np.union1d(np.asarray(times,int),dense_times).tolist()
    motion=evaluate(affine(skin,1),gpu(mesh.vertices),gpu(pack["weights"]),gpu(final)).cpu().numpy()
    if np.max(abs(motion[:,~edit]-pack["points"][:,~edit]))>.00025:raise ValueError("Protected motion")
    np.savez(dest/"correction.npz",**dict(pack,points=motion,shape=final))
    report=dict(source=record["files"]["assembly.glb"],origin=src.parent.name,patch=sha(patch/"fit.json"),
        rig=record["rig"],joints=LIMB,history=history,best=best,samples=45*128,metric=metric,tuning=True,
        maximum=float(np.linalg.norm(final-start,axis=2).max()),verify=times,separation=proof)
    if previous is not None:report["previous"]=dict(label=previous.parent.name,sha256=sha(previous/"fit.json"))
    save(dest/"fit.json",dict(report,files={p.name:sha(p) for p in dest.glob("*.npz")}))
    log("verified",metric,report["maximum"],len(times))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("parent","patch","output"):parser.add_argument(key)
    parser.add_argument("--steps",type=int,default=228)
    parser.add_argument("--previous")
    parser.add_argument("--local",action="store_true")
    parser.add_argument("--restore",nargs="+",type=float,help="Phase number, blend and welded vertex indices")
    args=parser.parse_args()
    light()
    unit=discover(ASSETS)["chariot_archer"]
    finish(*(output_folder(x,unit.name) for x in (args.parent,args.patch,args.output)),PixelCentre(unit),args.steps,
           output_folder(args.previous,unit.name) if args.previous else None,args.local,args.restore)