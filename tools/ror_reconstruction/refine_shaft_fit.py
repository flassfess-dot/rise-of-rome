"""Refit the newly exposed horse in every camera. Keep the driver, hardware and panel fixed."""
import argparse
import shutil
import numpy as np
import torch
import trimesh

from night_worker import save,sha
from refine_action_bundle import checked
from refine_cart_views import light,gpu
from refine_coach_fix import untangle
from refine_contours import Silhouettes,edge_faces
from refine_contact import detect
from refine_correct import corrections
from refine_fit import Skin
from refine_pitch_fit import evaluate
from refine_silhouette_fit import metric,length,bound
from refine_source import ASSETS,PixelCentre,discover,output_folder
from refine_subframe import affine
from refine_waist_sources import UNITS


def solve(seq,mesh,sk,pack,act,steps,limit):
    M=Silhouettes(seq,30,mesh)
    field=affine(sk,1)
    mat=field[...,:3].contiguous()
    ref=gpu(pack["points"])
    v=gpu(mesh.vertices)
    q=gpu(pack["shape"])
    live=gpu(act,torch.int32)
    w=gpu(pack["weights"])
    prior=v+q
    delta=torch.zeros_like(q)
    budget=gpu(act)[None,:,None]*limit
    a,b=gpu(edge_faces(mesh.faces)[:,:2],torch.long).T
    # Diffuse across neighbouring triangles, never across spatial near misses.
    degree=torch.bincount(torch.cat([a,b]),minlength=len(v)).clamp_min(1.)
    def avg(x):
        r=torch.zeros_like(x)
        r.index_add_(1,a,x[:,b])
        r.index_add_(1,b,x[:,a])
        return r/degree[None,:,None]
    def pose(d):
        return (ref+(mat@corrections(w,d)[...,None])[...,0]).contiguous()
    project=(w.T@w+.28*torch.eye(len(q),device=w.device)).inverse()@w.T
    contacts=gpu(mesh.faces,torch.int32)
    history=[]
    best=None
    velocity=torch.zeros_like(q)
    for it in range(steps+1):
        frac=it/steps
        x=pose(delta)
        if it%6==0 or it==steps:
            hits=detect(M.k,x,contacts)
            bad=contacts[hits[:,1:]].long().reshape(-1).unique()
            bad=bad[live[bad]>0]
            if len(bad):
                budget[:,bad]=torch.minimum(budget[:,bad],length(delta[:,bad]).max(0).values[None]*.47)
                delta=bound(delta,budget)
                x=pose(delta)
        grad,score=M.forces(x,limit=4.-2.4*frac,fine=.8+3.1*frac,per_view=True)
        if it%6==0 or it==steps:
            stat=(it,float(score.mean()),float(score.min()),len(bad),float(length(delta).max()))
            history.append(stat)
            merit=stat[1]-.000001*len(bad)
            if best is None or merit>best[0]:best=merit,it,delta.clone()
            if it%24==0 or it==steps:print(seq.unit.name,stat,flush=True)
        if it==steps:break
        g=(mat.transpose(-1,-2)@grad[...,None])[...,0]
        g=corrections(project,g)
        g=g/length(g).clamp_min(.0025)
        for _ in range(3 if frac<.55 else 1):g=.44*g+.56*avg(g)
        velocity=.57*velocity+.43*g
        alpha=.19*(1-frac)**1.11+.002
        delta-=alpha*velocity
        delta+=.13*(avg(delta)-delta)
        delta+=.14*(delta.roll(1,0)+delta.roll(-1,0)-2.*delta)
        delta=bound(delta,budget)
        for _ in range(2):
            adjust=metric(M,v,prior,prior+delta,live,True)
            delta+=bound(adjust,.12)
            shift=metric(M,ref,ref,pose(delta),live,False)
            d=(mat.transpose(-1,-2)@shift[...,None])[...,0]
            delta+=bound(corrections(project,d),.12)
            delta=bound(delta,budget)
    return best[2].cpu().numpy(),history,best[1]


def run(src,dest,seq,steps,limit,draft):
    info=checked(src,"fit.json")
    with np.load(src/"surface.npz") as p:m=trimesh.Trimesh(p["v"],p["f"],process=False)
    with np.load(src/"correction.npz") as p:pack=dict(p)
    tags=np.load(src/"parts.npz")["tag"]
    sk=Skin.load(src/"skin.npz")
    x,y,z=m.vertices.T
    act=(tags=="Horse")&(y>-165.)&(z>44.)&(abs(x)>7.)
    if not info["final"]:raise ValueError("Check input")
    delta,history,chosen=solve(seq,m,sk,pack,act,steps,limit)
    torch.cuda.empty_cache()
    q=pack["shape"]+delta
    info.update(refit=sha(src/"fit.json"),scores=history,chosen=chosen,final=not draft)
    if not draft:
        from refine_cart_views import Kernels
        m,q,turns,times,proof=untangle(Kernels(),m,sk,q,act)
        info.update(proof=proof,verify=times,history=turns)
    pts=evaluate(affine(sk,1),gpu(m.vertices),gpu(pack["weights"]),gpu(q)).cpu().numpy()
    if abs(pts[:,~act]-pack["points"][:,~act]).max()>.001:raise ValueError("Moved the frame or driver")
    dest.mkdir(exist_ok=False,parents=True)
    for f in ("parts.npz","skin.npz"):shutil.copyfile(src/f,dest/f)
    np.savez(dest/"surface.npz",v=m.vertices,f=m.faces)
    np.savez(dest/"correction.npz",**dict(pack,points=pts,shape=q,base=m.vertices))
    save(dest/"fit.json",dict(info,files={p.name:sha(p) for p in dest.iterdir()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("src","output"):parser.add_argument(arg)
    parser.add_argument("--steps",type=int,default=144)
    parser.add_argument("--limit",type=float,default=5.)
    parser.add_argument("--unit",choices=UNITS[:2],default=UNITS[0])
    parser.add_argument("--draft",action="store_true")
    args=parser.parse_args()
    light()
    run(output_folder(args.src,args.unit),output_folder(args.output,args.unit),
        PixelCentre(discover(ASSETS)[args.unit]),args.steps,args.limit,args.draft)