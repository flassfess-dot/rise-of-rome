"""Fit one smooth, symmetric wall profile to the whole walk, relative to the measured deck motion."""
import argparse
import numpy as np
import torch

from night_worker import save,sha
from refine_cart_fit import Guard,bounds,clip_shape
from refine_cart_views import compact,light
from refine_contours import Silhouettes,gpu
from refine_fit import Skin
from refine_pitch_glb import orientation
from refine_polish import load_surface
from refine_silhouette_fit import read
from refine_source import ASSETS,PixelCentre,discover,output_folder


def wall(v):
    # The body is a strip of 71 sections running round the open-ended box.
    # A single common offset at either side of the thick lip preserves its gauge.
    if len(v) not in (1136,1846):raise ValueError("Check body sections")
    p=v.reshape(71,-1,3)
    z=p[:,:,2]
    base=z.min(1)
    if np.ptp(base)>.1 or (np.ptp(z,axis=1)<12.).any():raise ValueError("Unexpected wall")
    curve=np.abs(np.arange(71)-35)
    x=np.arange(0.,36.,1.75)
    shape=np.exp(-.5*((curve[:,None]-x)/1.82)**2)
    shape/=shape.sum(1,keepdims=True)
    t=((z-base[:,None]-5.)/(np.ptp(z,axis=1)[:,None]-9.)).clip(0,1)
    h=(shape[:,None,:]*(t*t*(3.-2.*t))[:,:,None]).reshape(len(v),-1)
    side=np.ones_like(v)
    side[:,0]=np.clip(v[:,0]/13.,-1.,1.)
    return h,side

def fit(seq,mesh,skin,tag,points,angle,pivot,steps=160,rate=.09):
    M=Silhouettes(seq,30,mesh)
    base=np.array(mesh.vertices)
    chosen=tag=="Body"
    v,f=compact(base,mesh.faces,chosen)
    h,side=wall(v)
    index=skin.names.index("Detail.Frame")
    if np.any(skin.ids[chosen,0]!=index) or np.any(skin.weights[chosen,0]!=1.):
        raise ValueError("Body detached")
    # Bring each neighbour back into the stationary carriage frame for the
    # contact tests, then rotate the proposed shift out for image gradients.
    rotation=orientation(angle)
    local=pivot+((points-pivot)@rotation)
    if np.max(abs(local[:,chosen]-v))>.0007:raise ValueError("Non-rigid wall")
    guard=Guard(M.k,base,local,mesh.faces,chosen,h,side)
    test=bounds(gpu(v),gpu(f,torch.long))
    h,side,ref,vertices,rot=map(gpu,[h,side,points,v,rotation])
    faces=gpu(f,torch.long)
    def shape(w):return vertices+side*(h@w)
    w=torch.zeros((h.shape[1],3),device=h.device)
    opt=torch.optim.Adam([w],lr=rate)
    best=None
    for i in range(steps+1):
        frac=i/steps
        xyz=ref.clone()
        xyz[:,chosen]+=(shape(w)-vertices)@rot.transpose(1,2)
        grad,scores=M.forces(xyz,limit=3.-2*frac,fine=.75+3.25*(1.-(1.-frac)**1.85),per_view=True)
        if not i:start=scores.clone()
        mean=float(scores.mean())
        if best is None or mean>best[0]+1.e-7:
            hits=guard.check(w)
            if not len(hits):
                best=(mean,w.clone(),i,scores.clone())
            elif best is None:raise ValueError("Interference before fit")
            else:
                guard.frames.update(hits[:,0].tolist())
                guard.test=guard.full[sorted(guard.frames)].contiguous()
                guard.cache=None
                w.copy_(best[1])
                opt.state.clear()
                continue
        if not i%30 or i==steps:
            print(seq.unit.name,i,np.round([mean*100,float(scores.min())*100,
                 float((scores-start).min())*100,float((shape(w)-vertices).norm(dim=1).max())],5),
                 int((scores<start).sum()),len(guard.frames),flush=True)
        if i==steps:break
        g=(grad[:,chosen]@rot).mean(0)
        old=w.clone()
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"]=rate*(.04+.96*(1.-frac)**1.2)
        w.requires_grad_()
        q=shape(w)
        reg=test(q)[0]
        acc=w[2:]+w[:-2]-2.*w[1:-1]
        loss=(q*g).sum()+.002*w.square().sum()+.027*acc.square().sum()+6.*reg
        loss.backward()
        opt.step()
        w.requires_grad_(False)
        step=clip_shape(vertices,shape(old),shape(w),h,side,faces,w-old)
        shift,count=guard.try_step(old,step)
        for _ in range(10):
            q=shape(old+shift)
            _,area,mn,mx=test(q)
            if area>.62 and mn>.78 and mx<1.27 and (q-vertices).norm(dim=1).max()<10.:break
            shift*=.55
            guard.cache=None
        else:shift.zero_()
        w.copy_(old+shift)
    score,parameters,i,result=best
    offset=(side*(h@parameters)).cpu().numpy()
    return offset,dict(step=i,initial=float(start.mean()),updated=score,lowest=float(result.min()),
                       changed=int((result>start).sum()),worse=int((result<start).sum()),
                       maximum=float(np.linalg.norm(offset,axis=1).max()))

def run(unit,origin,fit_label,output,steps):
    name=unit.name
    still=fit_label=="stationary"
    folder=output_folder(origin if still else fit_label,name)
    evidence=folder/("result.json" if still else "fit.json")
    parent=read(evidence)
    src=output_folder(parent["rig"],name)
    if (not still and origin!=parent["origin"]) or any(sha(folder/f)!=h for f,h in parent["files"].items()):
        raise ValueError("Check input")
    dest=output_folder(output,name)
    if dest.exists():raise FileExistsError(dest)
    seq=PixelCentre(unit)
    mesh=load_surface(src,seq.orbit.meters_per_pixel)
    skin=Skin.load((src if still else folder)/"skin.npz")
    if still:angle,pivot=np.zeros(seq.period),np.zeros(3)
    else:
        with np.load(folder/"pitch.npz") as q:angle,pivot=q["angle"],q["pivot"]
    with np.load(output_folder(origin,name)/"standing.npz") as roles:tag=roles["roles"]
    with np.load(folder/"correction.npz") as p:
        if not np.array_equal(p["base"],mesh.vertices):raise ValueError("Vertex order changed")
        off,info=fit(seq,mesh,skin,tag,p["points"],angle,pivot,steps=steps)
    print(name,info,flush=True)
    dest.mkdir(parents=True,exist_ok=False)
    np.savez(dest/"wall.npz",offset=off)
    save(dest/"wall.json",dict(summary=info,source=sha(evidence),offset=sha(dest/"wall.npz")))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("origin","fit_label","output","name"):parser.add_argument(key)
    parser.add_argument("--steps",type=int,default=160)
    args=parser.parse_args()
    light()
    run(discover(ASSETS)[args.name],args.origin,args.fit_label,args.output,args.steps)