"""Fit one physical cart to all walking phases with a separate score for every image."""
import argparse
import json

import numpy as np
import torch
import trimesh

from night_worker import save,sha
from refine_cart_fit import fitted_body
from refine_cart_views import Evidence,FIXTURES,compact,light,project
from refine_contact import detect
from refine_contours import Kernels,gpu
from refine_source import discover,ASSETS,PixelCentre,output_folder
from refine_suite import verified


STEPS=(1.3,1.15,.85,.66,.5,.38,.31,.21,.16,.12)


class Samples:
    def __init__(self,k,seq,e,cache,v,f,poses,move,base):
        V,tri=compact(v,f,move)
        self.k,self.tri=k,gpu(tri,torch.int32)
        # Keep the actual pose-wise numerator/denominator for sensitivity tests.
        fixed,ff=compact(poses,f,~move)
        low=[];high=[]
        for d in range(32):
            a=seq.orbit.basis(d,30)
            x=V@a.T
            x[:,:2]+=seq.orbit.anchor
            low.append((x[:,:2].min(0)-15.).astype(int))
            high.append((x[:,:2].max(0)+15.).astype(int))
        lo=np.array(low);hi=np.array(high)
        wid=int((hi-lo).max()+1)
        self.wid=wid
        self.cam=e.cams.clone()
        self.cam[:,:2,-1]-=gpu(lo)
        blocks=[]
        for i in range(0,45,5):
            _,buf=project(k,gpu(fixed[i:i+5]),gpu(ff,torch.int32),self.cam,wid)
            vis=(buf==0)
            truth=gpu(np.stack([[np.asarray(seq.frame(d,t).getchannel("A").crop((u,w,u+wid,w+wid)))>127 for d,(u,w) in enumerate(lo)] for t in range(i,i+5)]),torch.bool)
            blocks.append(vis.to(torch.int8)*(truth.to(torch.int8)*2-1))
        count=torch.cat(blocks).transpose(0,1).contiguous()
        ray=count.reshape(32,45,-1).float()
        del blocks
        with np.load(cache/'evidence.npz') as data:
            self.initial=gpu(data['hit'].T)
            self.union=gpu(data['union'].T)
        # Sparse support: inside one continuously occluded region no edit can create evidence.
        self.cost=(-ray).clamp_min(0)
        self.gain=ray.clamp_min(0)
        self.old=self.score(gpu(V))
        if (self.old-gpu(base)).abs().max()>.0009:raise ValueError("Check replay of the starting candidate")

    def score(self,trial):
        _,buf=project(self.k,trial[None].contiguous(),self.tri,self.cam,self.wid)
        m=(buf[0]!=0).reshape(32,-1,1).float()
        return (self.initial+torch.bmm(self.gain,m).squeeze(2).float())/(self.union+torch.bmm(self.cost,m).squeeze(2).float())


def merit(base,ref,delta,offset):
    """Use percentage points. Penalize degraded directions, the worst pose and lost coverage."""
    q=base*100.+delta
    edge=q-ref*100.
    views=delta.mean(1)
    low=q.min()-base.min()*100.
    regress=np.minimum(0.,delta)
    return (delta.mean()+.18*np.minimum(0.,views.min())+.18*np.minimum(0.,low-.04)
        +.11*np.minimum(0.,edge.min()-.045)+.40*regress.mean()-.00034*np.mean(offset**2))


def modes(V,labels,dp,added):
    x,y,z=V.T
    a=np.abs(x)
    pieces=[]
    names=[]
    def add(name,t,b,axes=(0,1,2),vector=None):
        h=np.isin(labels,t)*np.broadcast_to(b,(len(V),))
        for axis in axes:
            v=np.zeros_like(V)
            if vector is None:v[:,axis]=h*np.where(axis==0,np.clip(x/12.,-1.,1.),1.)
            else:v[:]=h[:,None]*vector
            if np.max(abs(v))>.01:
                pieces.append(v)
                names.append(name+"_"+str(axis))
    def ramp(x):
        t=np.clip(x,0.,1.)
        return t*t*(3.-2.*t)
    def g(b,s):return np.exp(-.5*np.square(b/s))
    # Globally fitted direction per surface in addition to the local family.
    for t in FIXTURES:
        add("fit_"+t,t,1.,[0],dp)
    for front,height in [(True,135.),(False,132.)]:
        fillet=(y<53.)==front
        top=fillet*ramp((z-70.)/(height-70.))
        add("rake"+str(front),["Upright","Trim"],top)
        add("crest"+str(front),"Trim",fillet*ramp((z-height)/(40. if front else 19.)))
    front=ramp((z-55.)/45.)
    for j,(cx,cy,rad) in enumerate([(0,-5,20),(35,13,16),(42,37,11),(42,55,12),(44,75,11)]):
        add("shell"+str(j),"Body",front*g(a-cx,27.)*g(y-cy,rad))
    for j,(cx,cy,cz,s) in enumerate([(0,-10,125,18),(33,-6,125,17),(56,21,124,14),(46,50,123,13),(46,59,107,9)]):
        add("rail"+str(j),"Rail",g(a-cx,s)*g(y-cy,s)*g(z-cz,14.))
    for j,(cx,cy,cz,s) in enumerate([(32,15,45,11),(29,47,44,12),(50,26,52,10),(49,47,45,10),(49,69,50,11)]):
        low=np.arange(len(V))>=len(V)-added
        add("support"+str(j),"Frame",low*g(a-cx,7.)*g(y-cy,s)*g(z-cz,14.),[0,2])
    return np.array(pieces),names


def read_scores(src):
    scores=np.asarray(json.loads((src/"scores.json").read_bytes())["values"])[:,:,1,0]
    if scores.shape!=(32,45):raise ValueError("Expected a complete 32 by 45 reference")
    return scores


def controls(src,cache,guide):
    if src.name!="chariot_archer" or not verified(src):raise ValueError("Expected the finished archer")
    parent=json.loads((src/"standing.json").read_bytes())["finish"]
    previous=output_folder(parent["version"],src.name)
    record=json.loads((guide/"fit.json").read_bytes())
    if (not verified(previous) or sha(previous/"walk.glb")!=parent["source"]
            or sha(src/"walk.glb")!=record["source"] or sha(guide/"fit.npz")!=record["hash"]
            or sha(cache/"evidence.npz")!=record["evidence"]):
        raise ValueError("Stale preliminary fit")
    with np.load(src/"standing.npz") as parts,np.load(src/"correction.npz") as data,np.load(src/"surface.npz") as surf:
        tags=parts["roles"]
        v,poses,f=data["base"],data["points"],surf["f"]
    move=np.isin(tags,FIXTURES)
    V=v[move]
    with np.load(guide/"fit.npz") as fit:
        if (not np.array_equal(fit["vertex"],np.flatnonzero(move))
                or not np.array_equal(fit["reference"],V) or not np.array_equal(fit["labels"],tags[move])):
            raise ValueError("Incorrect preliminary surfaces")
        dirs,names=modes(V,tags[move],fit["delta"],parent["vertices"])
    return previous,v,f,poses,tags,move,dirs,names


def solve(src,cache,guide,dest):
    previous,v,f,poses,tags,move,dirs,names=controls(src,cache,guide)
    V=v[move]
    mesh=trimesh.Trimesh(v,f,process=False)
    k=Kernels()
    seq=PixelCentre(discover(ASSETS)[src.name])
    base,ref=read_scores(src),read_scores(previous)
    obs=Samples(k,seq,Evidence.load(src,cache,k),cache,v,f,poses,move,base)
    # First reject contact on six widely spaced poses, then check every key.
    AA=np.concatenate([v[None],poses])
    lo,hi=V.min(0)-15.,V.max(0)+15.
    neighbours=np.all((AA.min(0)[f].min(1)<=hi)&(AA.max(0)[f].max(1)>=lo),axis=1)
    checks=gpu(f[neighbours],torch.int32);active=gpu(move[f[neighbours,0]],torch.bool)
    K=gpu(AA[[0,6,14,23,31,44]])
    allK=gpu(AA);choice=gpu(move,torch.bool)
    def ok(trial,full=False):
        a=allK if full else K
        a[:,choice]=gpu(trial)
        h=detect(k,a,checks)
        return not len(h) or not active[h[:,1:]].any()

    def change(q):
        return (obs.score(gpu(q))-obs.old).cpu().numpy()
    def rank(q):
        return merit(base,ref,change(q)*100.,q-V)
    coef=np.zeros(len(dirs));x=V.copy()
    opt=rank(x);rng=np.random.default_rng(423)
    best=None
    for i,rate in enumerate(STEPS):
        order=np.arange(len(dirs))
        if i:rng.shuffle(order)
        for j in order:
            pick=[]
            for scale in [1.,-.84,.45,-.35]:
                step=rate*scale
                if abs(coef[j]+step)>3.8:continue
                q=x+dirs[j]*step
                if np.max(np.linalg.norm(q-V,axis=1))>=12.:continue
                score=rank(q)
                if score>opt+.000025:pick.append((score,step,q))
            for score,step,q in sorted(pick,key=lambda a:-a[0]):
                if ok(q) and ok(q,True):
                    x=q;coef[j]+=step;opt=score
                    break
        delta=change(x)
        print(i,round(float(opt),6),float((base+delta).mean()),float((base+delta-ref).min()),flush=True)
        if delta.mean(1).min()<=0 or (base+delta-ref).min()<=0 or (base+delta).min()<base.min():continue
        try:fitted_body(mesh,tags,np.flatnonzero(move),V,x-V)
        except ValueError:continue
        best=(coef.copy(),x-V,base+delta)
    if best is None:raise ValueError("No acceptable candidate")
    publish(src,cache,guide,dest,names,*best)


def publish(src,cache,guide,dest,axes,coef,delta,scores):
    previous,v,f,_,tags,move,dirs,names=controls(src,cache,guide)
    V=v[move]
    if (list(axes)!=names or not np.isfinite(coef).all() or np.max(abs(coef))>3.8
            or not np.allclose(delta,np.einsum("i,ijk->jk",coef,dirs),atol=1.e-9,rtol=0.)):
        raise ValueError("The search coefficients do not reproduce the surface")
    before=read_scores(src)
    if (scores.shape!=before.shape or not np.isfinite(scores).all() or scores.max()>1.
            or (scores-before).mean(1).min()<=0 or scores.min()<=before.min()
            or np.min(scores-read_scores(previous))<=0):
        raise ValueError("Check worst pose, all views and original baseline")
    fitted_body(trimesh.Trimesh(v,f,process=False),tags,np.flatnonzero(move),V,delta)
    dest.mkdir(parents=True,exist_ok=False)
    np.savez(dest/"fit.npz",reference=V,vertex=np.flatnonzero(move),labels=tags[move],
             delta=delta,params=coef,axes=names,estimated=scores)
    save(dest/"fit.json",dict(name=src.name,reference_version=src.parent.name,source=sha(src/"walk.glb"),
         hash=sha(dest/"fit.npz"),evidence=sha(cache/"evidence.npz"),cache=cache.parent.name,
         guide=guide.parent.name,guide_hash=sha(guide/"fit.npz"),before=float(before.mean()),after=float(scores.mean()),
         worst=float(scores.min()),improved=int((scores>before).sum())))


def verify_local(folder,body,points,tags):
    record=json.loads((folder/"fit.json").read_bytes())
    name=folder.name
    src=output_folder(record["reference_version"],name)
    cache=output_folder(record["cache"],name)
    guide=output_folder(record["guide"],name)
    _,v,f,poses,labels,move,dirs,names=controls(src,cache,guide)
    if (not np.array_equal(body.vertices,v) or not np.array_equal(body.faces,f) or not np.array_equal(points,poses)
            or not np.array_equal(tags,labels) or record["source"]!=sha(src/"walk.glb")
            or record["hash"]!=sha(folder/"fit.npz") or record["guide_hash"]!=sha(guide/"fit.npz")
            or record["evidence"]!=sha(cache/"evidence.npz")):
        raise ValueError("Wrong body, fit or cache for local changes")
    with np.load(folder/"fit.npz") as fit:
        delta=np.einsum("i,ijk->jk",fit["params"],dirs)
        if (names!=list(fit["axes"]) or not np.array_equal(np.flatnonzero(move),fit["vertex"])
                or not np.array_equal(v[move],fit["reference"])
                or not np.allclose(fit["delta"],delta,atol=1.e-9,rtol=0.)):
            raise ValueError("Changed fit coefficients")
        return fit["vertex"],fit["delta"],src


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("source","cache","guide","output"):parser.add_argument(arg)
    args=parser.parse_args()
    light()
    solve(*(output_folder(ver,"chariot_archer") for ver in vars(args).values()))