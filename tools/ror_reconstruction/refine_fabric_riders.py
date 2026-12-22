"""Balance stationary temporal pairs against the chromatic edges of cavalry details."""
import argparse
from PIL import Image

from night_worker import save,sha
from refine_action_bundle import checked
from refine_cart_views import light
from refine_fabric import load,inventory
from refine_source import output_folder,discover,ASSETS
from refine_texture_detail import acceptable
import torch
import numpy as np
from refine_contours import gpu
from refine_texture_detail import predict,quality,observe,sample_indices
from refine_robe_linen import interpolate

@torch.no_grad()
def bind(image,rays,links,spacing=2.,damp=1.5,edge=.65,detail=.18,iters=24):
    size=len(image)
    side=round((size-1)/spacing)+1
    device=rays.device
    # A balanced sample of pairs across directions, time and spatial neighbours.
    count=min(3200000,len(rays))
    left=sample_indices(len(rays),count,device)
    column=torch.arange(count,device=device)%4
    idx=links[left,(column-1).clamp(min=0)].long()
    right=torch.where(idx>=0,idx,left)
    start=gpu(image)
    pair=torch.cat((left,right))
    xy=rays[pair,:2]
    true=rays[pair,2:]
    actual=predict(start,xy)
    err=true-actual
    diff=true[:count]-true[count:]
    m=diff.abs().amax(1)
    conf=(24./(1.+err.square().mean(1)).sqrt()).clamp(max=1.)
    # Learn edge residuals only if the coloured edge is supported from this angle.
    motion=(1.+(m/9.).square()).reciprocal()
    factor=torch.where(column<2,motion*damp,edge*((m-10.)/36.).clamp(.06,1.))
    factor*=torch.where(idx<0,0.,1.)
    uv=(xy*(side-1)).clamp(0,side-1.)
    x,y=uv.long().clamp_max(side-2).T
    xx,yy=uv.T
    i=y*side+x
    ids=torch.stack((i,i+1,i+side,i+side+1),1)
    dx,dy=xx-x,yy-y
    w=torch.stack(((1.-dx)*(1.-dy),dx*(1.-dy),(1.-dx)*dy,dx*dy),1)
    base=torch.zeros((side*side,3),device=device)
    den=torch.zeros_like(base[:,:1])
    den.index_add_(0,ids.flatten(),w.reshape(-1,1))
    reg=den.clamp(1,28)*.055+.16
    smooth=den.clamp(1,28)*.42
    # Retain sharp features whose colour gradients agree across projections.
    sim=((actual[:count]-actual[count:])*diff).sum(1)/diff.square().sum(1).clamp(min=1.)
    wanted=diff*torch.where(column>=2,detail*sim.clamp(0,1.3),0.)[:,None]
    for _ in range(iters):
        residual=err-(base[ids]*w[:,:,None]).sum(1)
        rel=residual[:count]-residual[count:]+wanted
        coeff=factor*(1.+rel.square().mean(1)/24.**2).rsqrt()
        strength=(1.+residual.square().mean(1)/21.**2).rsqrt()*conf
        step=strength[:,None]*residual
        step[:count]+=coeff[:,None]*rel
        step[count:]-=coeff[:,None]*rel
        mass=strength+coeff.repeat(2)*1.6
        change=torch.zeros_like(base)
        norm=torch.zeros_like(den)
        change.index_add_(0,ids.flatten(),(w[:,:,None]*step[:,None]).reshape(-1,3))
        norm.index_add_(0,ids.flatten(),(w*mass[:,None]).reshape(-1,1))
        v=base.view(side,side,3)
        neighbour=torch.nn.functional.avg_pool2d(v.permute(2,0,1)[None],3,1,1,count_include_pad=False)[0].permute(1,2,0)
        change+=smooth*(neighbour.reshape(-1,3)-base)-base*reg
        base+=.97*change/(norm+reg+smooth)
        base.clamp_(-27.,27.)
    correction=interpolate(base.reshape(side,side,3),size,size,False)
    return (start+correction).round().clamp(0,255)


RIDERS={"cavalry":(1.70,7.2,3.2,.52),"heavy_cavalry":(1.65,4.1,3.5,.42)}


def improved(rec,score):
    prior=rec["after"]
    return (acceptable(rec["before"],score) and score["jumps"]<prior["jumps"]*.85
            and score["still"]<prior["still"] and score["noise"]<prior["noise"]
            and score["motion"]<prior["motion"] and score["edge_mae"]<prior["edge_mae"]
            and score["contrast"]>=prior["contrast"]*.99)


def finish(n,row,db,src,dest):
    rec=checked(src,"detail.json")
    path,seq,angle,data=load(n,row,db)
    if sha(path)!=rec["source"] or sha(seq.unit.sheet)!=rec["sheet"]:raise ValueError("Check prior")
    r,l=observe(seq,angle,data)
    tex=bind(np.array(Image.open(src/"base.png")),r,l,*RIDERS[n])
    result=quality(tex,r,l)
    print(n,result,flush=True)
    if not improved(rec,result):raise ValueError("Do not replace previous choice")
    dest.mkdir(parents=True,exist_ok=False)
    Image.fromarray(tex.byte().cpu().numpy()).save(dest/"base.png")
    rec["options"]["linked"]=result
    save(dest/"detail.json",dict(rec,selection="linked",after=result,prior=sha(src/"detail.json"),
                                  files={"base.png":sha(dest/"base.png")}))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("choices")
    cli.add_argument("output")
    args=cli.parse_args()
    light()
    rows=inventory()
    db=discover(ASSETS)
    for n in RIDERS:
        finish(n,rows[n],db,output_folder(args.choices,n),output_folder(args.output,n))