"""Preserve ticketed attachments during the last contour adjustment after a topology edit."""
import argparse
import time
import numpy as np
import torch
import trimesh

from night_worker import sha,save
from refine_cart_views import project,gpu,Kernels,light
from refine_contours import edge_faces
from refine_correct import schedule
from refine_fit import Skin
from refine_guard_correct import triangle_ratios,soften
from refine_impact import sweep
from refine_pitch_fit import evaluate,confirm
from refine_silhouette_fit import optimize,read
from refine_source import discover,ASSETS,PixelCentre,output_folder
from refine_subframe import affine
from refine_tail_link import optimize_links


def relative(mesh,skin,base,trial,log):
    """Check only the last, small contour edit against the newly stitched motion."""
    faces=gpu(mesh.faces,torch.long)
    edges=gpu(edge_faces(mesh.faces)[:,:2],torch.long)
    field=affine(skin,16)
    v=gpu(mesh.vertices)
    w=gpu(schedule(45,len(base),16))
    seed=gpu(base)
    delta=gpu(trial-base)
    radius=torch.ones(len(v),device=v.device)
    for it in range(10):
        q=seed+radius[None,:,None]*delta
        bad=torch.zeros(len(v),device=v.device,dtype=torch.bool)
        stats=[]
        for start in [-1,*range(0,len(field),24)]:
            if start<0:
                x,y=v+seed,v+q
            else:
                r=slice(start,start+24)
                x=evaluate(field[r],v,w[r],seed)
                y=evaluate(field[r],v,w[r],q)
            area,stretch=triangle_ratios(x,y,faces,edges)
            bad[faces[(area<.48).any(0)].flatten()]=True
            bad[edges[((stretch<.72)|(stretch>1.3)).any(0)].flatten()]=True
            stats.append((area.min(),stretch.min(),stretch.max()))
        if not bad.any():
            a,b,c=torch.stack([torch.stack(row) for row in stats]).T
            return q.cpu().numpy(),dict(area=float(a.min()),short=float(b.min()),long=float(c.max()),samples=len(w))
        log("reducing",it,int(bad.sum()))
        radius*=.23+.77*soften(faces,bad,4)
    raise ValueError("Degenerate triangles during contour edit")


def guard_motion(mesh,skin,start,proposed,k,edit,log):
    """Check a local contour correction against the fixed parts and the entire swept cycle."""
    for iteration in range(7):
        final,metric=relative(mesh,skin,start,proposed,log)
        hits=sweep(k,mesh,skin,final,128)
        active,times,proof=confirm(mesh,skin,final,hits,skin.names.index("Detail.Frame"))
        log("contacts",len(hits),len(active))
        if not len(active):break
        mask=np.zeros(len(mesh.vertices),bool)
        mask[mesh.faces[active[:,1:]].ravel()]=True
        if not np.any(mask&edit):raise ValueError("Contacts on fixed assembly "+str(active[:5]))
        scale=soften(gpu(mesh.faces,torch.long),gpu(mask,torch.bool),6).cpu().numpy()
        proposed=start+(final-start)*scale[None,:,None]
    else:raise ValueError("Contacts after contour edit")
    if not np.array_equal(final[:,~edit],start[:,~edit]):raise ValueError("Altered protected motion")
    return final,metric,times,proof


def finish(src,brush,dest,seq,steps,previous=None):
    begin=time.monotonic()
    def log(*a):print(src.name,round(time.monotonic()-begin,1),*a,flush=True)
    evidence=read(brush/"fit.json")
    if (evidence["source"]!=sha(src/"result.json") or evidence["walk"]!=sha(seq.unit.sheet)
            or any(sha(brush/f)!=h for f,h in evidence["files"].items())):
        raise ValueError("Stale tail geometry")
    dest.mkdir(exist_ok=False,parents=True)
    with np.load(brush/"surface.npz") as data:
        mesh=trimesh.Trimesh(data["v"],data["f"],process=False)
    old=np.load(brush/"brush.npz")["old"]
    label=np.load(src/"standing.npz")["roles"]
    tag=np.r_[label[old],np.repeat("Horse",len(mesh.vertices)-len(old))]
    skin=Skin.load(brush/"skin.npz")
    with np.load(brush/"correction.npz") as data:pack=dict(data)
    k=Kernels()
    field=affine(skin,1)
    v=gpu(mesh.vertices)
    q=gpu(pack["shape"])
    w=gpu(pack["weights"])
    if previous is not None:
        check=read(previous/"fit.json")
        if check["brush"]!=sha(brush/"fit.json") or any(sha(previous/f)!=h for f,h in check["files"].items()):
            raise ValueError("Check previous fit")
        with np.load(previous/"correction.npz") as prev:q=gpu(prev["shape"])
        links=np.load(previous/"links.npz")["control"]
    else:
        x,y=np.int32(np.array(seq.orbit.anchor)+.5)-[108,164]
        cams=np.stack([np.column_stack([seq.orbit.basis(d,30),[*np.subtract(seq.orbit.anchor,[x,y]),0]]) for d in range(32)])
        rgba=np.stack([[np.asarray(seq.frame(d,t))[y:y+216,x:x+216] for d in range(32)] for t in range(seq.period)])
        with np.load(src/"correction.npz") as prev:initial=gpu(prev["points"])
        orig=np.load(brush/"brush.npz")["source"]
        _,z=project(k,initial,gpu(orig,torch.int32),gpu(cams),216)
        errors=((gpu(rgba[:,:,40:168,44:172,3])>127)!=(z[:,:,40:168,44:172]!=0)).sum((2,3))
        del z
        q,links=optimize_links(k,v,mesh.faces,tag,field,q,w,cams,rgba,errors,260,log)
        del initial,rgba
    start=q.cpu().numpy()
    p=evaluate(field,v,w,q).cpu().numpy()
    np.savez(dest/"links.npz",shape=start,points=p,control=links)
    reference=np.array(read(src/"scores.json")["values"])[:,:,1,0].T
    # Keep every altered surface, both mounting areas and the supported figure pinned.
    x,y,z=mesh.vertices.T
    edit=(tag=="Horse")&((y<-38.)|(z<40.))
    edit|=(tag=="Driver")&(z>128.)
    edit[len(old):]=False
    torch.cuda.empty_cache()
    cap,margin=(.135,.00072) if previous is not None else (.44,.00043)
    proposed,history,best,k=optimize(seq,mesh,skin,start,pack["weights"],p,edit,steps,cap,log,
                                    target_scores=reference,margin=margin)
    proposed[:,~edit]=start[:,~edit]
    torch.cuda.empty_cache()
    final,metric,times,proof=guard_motion(mesh,skin,start,proposed,k,edit,log)
    motion=evaluate(field,v,w,gpu(final)).cpu().numpy()
    np.savez(dest/"correction.npz",**dict(pack,points=motion,shape=final))
    report=dict(brush=sha(brush/"fit.json"),history=history,best=best,samples=45*128,metric=metric,
                maximum=float(np.linalg.norm(final-start,axis=2).max()),verify=times,separation=proof)
    if previous is not None:report["previous"]=dict(label=previous.parent.name,sha256=sha(previous/"fit.json"))
    save(dest/"fit.json",dict(report,files={p.name:sha(p) for p in dest.glob("*.npz")}))
    log("verified",metric,report["maximum"],len(times))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("parent","brush","output"):parser.add_argument(key)
    parser.add_argument("--steps",type=int,default=225)
    parser.add_argument("--previous")
    args=parser.parse_args()
    light()
    unit=discover(ASSETS)["chariot"]
    finish(*(output_folder(x,unit.name) for x in (args.parent,args.brush,args.output)),PixelCentre(unit),args.steps,
           output_folder(args.previous,unit.name) if args.previous else None)