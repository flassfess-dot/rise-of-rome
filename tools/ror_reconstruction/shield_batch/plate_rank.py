"""Candidate-independent visibility and semantic support from the registered walk."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
from watchmesh import ROOT5, SRC, PROFILES, unit, basis, read_mesh, face_pass, visible, ROOT, native, sha
from refine_parts_gate import gate_masks
from refine_shield_rank import rank_masks

# Centre on rim, outward vector, projected horizontal and vertical radii, curvature and thickness.
SHAPES={
 "broadsword":([.193,-.268,1.15],[.19,-.98,-.015],.295,.297,.102,.026),
 "hoplite":([.201,-.393,.911],[.317,-.925,.18],.365,.561,.091,.031),
 "phalanx":([.23,-.241,.963],[.253,-.958,-.018],.324,.517,.112,.026),
 "slinger":([.357,-.09,1.087],[.912,-.335,.24],.20,.20,.019,.027),
 "heavy_cavalry":([.307,-.505,1.734],[.662,-.581,.49],.302,.302,.061,.027),
}

class Shape:
    def __init__(self,name):
        self.name=name
        self.path=SRC/name/"walk.glb"
        self.dest=ROOT5/name
        c,axis,self.w,self.h,self.s,self.th=SHAPES[name]
        self.c=np.array(c)
        self.r=basis(axis)
        self.grid=np.array([self.w,self.h])
        self.rect=name=="phalanx"
        self.sling=name=="slinger"

    def profile(self,x,y):
        u,v=x/self.w,y/self.h
        if self.rect:
            edge=(abs(u)**10+abs(v)**10)**.1
            shape=self.s*(1-u*u)-.007*v**2+.037*np.exp(-((x/.086)**2+(y/.083)**2)*1.6)
        else:
            edge=np.hypot(u,v)
            shape=self.s*(1-edge**2)
        return edge,shape

    def inside(self,p):
        x,y,z=((p-self.c)@self.r).T
        edge,height=self.profile(x,y)
        return edge,height-z

    def track(self,a,q):
        r=[Rotation.align_vectors(p-p.mean(0),a-a.mean(0))[0].as_matrix() for p in q]
        r=np.array(r)
        c=q.mean(1)+r@(self.c-a.mean(0))
        return c,r@self.r


def evidence(name):
    cfg=Shape(name)
    src=cfg.dest
    data=np.load(src/'observed.npz')
    q,ref,scale,anchor,views=[data[k] for k in ('q','ref','scale','anchor','basis')]
    v,n,f,*_=read_mesh(cfg.path)
    if sha(cfg.path)!=data['sha']:raise ValueError(name)
    edge,err=cfg.inside(v)
    initial=(edge<.85)&(abs(err)<.05)&(n@cfg.r[:,2]>.5)
    c,R=cfg.track(v[initial],q[:,initial])
    buffers=face_pass(f)
    lib=native(ROOT)
    # Save the visible face at every foreground pixel and a separate binary reference.
    points=q[:,f].mean(2)
    offsets=[0]
    faces=[];support=[]
    for d,view in enumerate(views):
        for k,pos in enumerate(q):
            proj=pos@view.T/scale
            proj[:,:2]+=anchor
            index=visible(lib,proj,buffers,ref.shape[2])
            ok=index>=0
            j=index[ok]
            x,y,z=((points[k,j]-c[k])@R[k]).T
            radius,surface=cfg.profile(x,y)
            r,g,b,a=ref[d,k][ok].astype(float).T
            blue=(b>1.18*r+5)
            neutral=(abs(r-b)<37)&(abs(g-b)<37)
            gold=(r>1.12*b)&(g>.40*r)&(g<1.01*r)
            color=blue|neutral
            if name in ("broadsword","slinger"):color=gold|neutral
            if name in ("hoplite","heavy_cavalry"):color|=gold
            depth=.068 if cfg.sling else .096
            target=(a>127)&color&(radius<1.04)&(z-surface> -depth)&(z-surface<.061)
            faces.append(j.astype(np.int32));support.append(target)
            offsets.append(offsets[-1]+len(j))
    ids=np.concatenate(faces)
    good=np.concatenate(support)
    np.savez(src/'evidence.npz',face=ids,good=good,offsets=offsets)
    print(name,len(ids),good.sum(),flush=True)


def choose(name):
    cfg=Shape(name)
    src=cfg.dest
    pk=np.load(src/'p3.npz')
    edges,err=cfg.inside(read_mesh(cfg.path)[0])
    src_data=np.load(src/'mesh.npz')
    faces=src_data['f']
    masks=pk["masks"].reshape(-1,len(faces))
    if not (np.array_equal(pk["prompt_face"],np.load(src/"picks.npz")['face'].ravel()) and pk['zup']):
        raise ValueError("Unexpected P3-SAM prompt order or orientation")
    observations=np.load(src/"evidence.npz")
    j,good,off=[observations[k] for k in ("face","good","offsets")]
    tp=[];fp=[]
    for mask in masks:
        predicted=mask[j]
        tp.append(np.add.reduceat(predicted&good,off[:-1],dtype=np.int64))
        fp.append(np.add.reduceat(predicted&~good,off[:-1],dtype=np.int64))
    tp=np.array(tp).reshape(len(masks),32,-1)
    fp=np.array(fp).reshape(tp.shape)
    fn=np.add.reduceat(good,off[:-1],dtype=np.int64).reshape(1,32,-1)-tp
    info=gate_masks(tp,fp,fn)
    scores=rank_masks(tp,fp,fn)
    winner=info["winner"]
    # Resolve nearly identical proposals by using their common surface for tracking.
    chosen=masks[winner].copy()
    accepted=[winner]
    for alt in np.unique(scores["leave_one_out"]):
        if alt==winner:continue
        overlap=(chosen&masks[alt]).sum()/(chosen|masks[alt]).sum()
        if overlap<.90:raise ValueError("Ambiguous part, cannot transfer")
        chosen &= masks[alt]
        accepted.append(int(alt))
    votes=np.bincount(j[good],minlength=len(faces))/np.maximum(np.bincount(j,minlength=len(faces)),1)
    reliable=chosen&(votes>.60)&(edges[faces].mean(1)<1.02)&(abs(err[faces].mean(1))<.055)
    if reliable.sum()<80:raise ValueError("Insufficient independent surface, "+name)
    report=dict(info,consensus=accepted,**dict(proposals=len(masks),input=sha(cfg.path),source=sha(src/'p3.npz'),raw=int(chosen.sum()),tracked=int(reliable.sum()),
             observations=tp.shape[1]*tp.shape[2],prompt=int(winner//3)+1,variant=int(winner%3)+1,
             jackknife=sum(w==winner for w in scores['leave_one_out']),rank=scores))
    (src/'selection.json').write_text(json.dumps(report,indent=2))
    print(name,info,report['jackknife'],report['tracked'],flush=True)
    np.savez(src/'chosen.npz',raw=chosen,tracked=reliable,ratings=votes,tp=tp,fp=fp,fn=fn)
    return reliable
