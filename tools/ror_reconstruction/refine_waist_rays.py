"""Visible, region-specific colour observations for a moving figure inside a cart."""
import argparse
import numpy as np
import torch

from night_worker import sha,save
from refine_action_bundle import checked
from refine_cart_views import Kernels,light,gpu
from refine_driver_paint import surface
from refine_silhouette_fit import read
from refine_source import output_folder
from refine_waist_sources import UNITS,SIZE
from refine_waist_track import mesh_data,region
from rig_gltf import read_mesh


def rays(k,p,cam,faces,chosen,uv,raw):
    f=gpu(faces,torch.int32)
    use=gpu(faces[chosen[faces].all(1)],torch.int32)
    matrix=gpu(cam)
    points=gpu(p)
    coords=gpu(uv)
    n=points.shape[1]
    xy=torch.empty((1,32,n,3),device="cuda")
    depth=torch.zeros((1,32,SIZE,SIZE),device="cuda",dtype=torch.int32)
    dest=torch.empty((32,SIZE,SIZE,2),device="cuda")
    im=gpu(raw,torch.uint8)
    out=[]
    for t in range(points.shape[0]):
        depth.zero_()
        dest.fill_(-1.)
        k.call("project",n,32,1,points[t],matrix,xy,n)
        k.call("depth",len(f),32,1,xy,f,depth,n,len(f),SIZE)
        k.call("atlas_coords",len(use),32,1,xy,use,depth,coords,dest,n,len(use),SIZE)
        d,y,x=torch.where((dest[...,0]>=0)&(im[:,t,:,:,3]>127))
        color=im[d,t,y,x,:3].float()
        out.append(torch.cat([dest[d,y,x],color,torch.stack([d,y,x,d*0+t],1)],1))
    return torch.cat(out)


def align(reference,other,samples):
    # Register a small translation per view from interior material points,
    # then score independently on all pixels that project onto the figure.
    d,y,x=samples[:,5:8].long().T
    fixed=reference[d,y,x,:3].float()
    if not torch.equal(samples[:,2:5],fixed):raise ValueError("Check first phase")
    n=other.shape[1]
    samples2=torch.arange(0,len(samples),11,device=d.device)
    views=d[samples2]
    base=fixed[samples2]
    idx=torch.arange(n,device=d.device)[:,None]
    count=torch.bincount(views,minlength=32)
    shift=torch.zeros((n,32,2),device=d.device,dtype=torch.long)
    for step in (3,1):
        choices=torch.cartesian_prod(*[torch.arange(-2,3,device=d.device)*step for i in range(2)])
        penalty=[]
        for delta in choices:
            off=shift+delta
            j,i=off[:,views].unbind(-1)
            target=other[views,idx,(y[samples2]+j).clamp(0,SIZE-1),(x[samples2]+i).clamp(0,SIZE-1)]
            err=(target[:,:,:3].float()-base).abs().mean(2)
            cost=torch.where(target[:,:,3]>127,err.clamp_max(44.),44.)
            value=cost.new_zeros((n,32)).scatter_add_(1,views[None].expand(n,-1),cost)
            penalty.append(value/count.clamp_min(1)+.012*off.float().square().sum(2))
        shift+=choices[torch.stack(penalty).argmin(0)]
    oy,ox=shift[:,d].unbind(2)
    a=y+oy
    b=x+ox
    target=other[d,idx,a.clamp(0,SIZE-1),b.clamp(0,SIZE-1)]
    err=(target[:,:,:3].float()-fixed).abs().mean(2)
    agree=(target[:,:,3]>127)&(err<24.)&(a>=0)&(b>=0)&(a<SIZE)&(b<SIZE)
    counts=torch.bincount(d,minlength=32)
    support=err.new_zeros((n,32)).scatter_add_(1,d[None].expand(n,-1),agree.float())/counts.clamp_min(1)
    accept=(support>.56)&(counts>250)
    good=agree&accept[:,d]
    rm=good.sum(0)
    # One robust vote per supporting action and surface point. It cannot
    # outweigh a track seen during most of the actual walk.
    ok=rm>=3
    if not ok.any():return samples[:0],dict(views=0,raw=0,accepted=0)
    avg=(target[:,:,:3].float()*good[...,None]).sum(0)/rm[:,None].clamp_min(1)
    result=samples[ok].clone()
    result[:,2:5]=avg[ok]
    return result,dict(views=int(accept.sum()),raw=int(rm[ok].sum()),accepted=int(ok.sum()))


def collect(source,fit,dest):
    checked(fit,"fit.json")
    records=read(source/"data.json")
    if records["unit"]!=fit.name:raise ValueError("Check unit")
    def load(act):
        item,=[r for r in records["sheets"] if r["action"]==act and r["scale"]==4]
        if sha(source/item["crops"])!=item["sha256"]:raise ValueError("Modified observations")
        return np.load(source/item["crops"])
    pack,role,faces,weld=mesh_data(fit)
    name=fit.name
    _,norm,tri,uv,tex=read_mesh(fit/"walk.glb")
    v=pack["base"][weld]
    chosen=region(v,role[weld],name)&(v[:,2]<132.)
    start=int((uv[chosen]*(len(tex)-1)).min())//128*128
    valid,pos,halo,edge=surface(v,norm,tri,uv,tex,chosen.astype(np.int32)*2,start)
    local=(uv*(len(tex)-1)-start)/(len(tex)-start-1)
    cams=np.load(source/"cameras.npz")["cams"]
    images=load("walk")
    data=rays(Kernels(),pack["points"][:,weld],cams,tri,chosen,local,images)
    anchor=data[data[:,8]==0]
    dest.mkdir(exist_ok=False,parents=True)
    stats={}
    np.save(dest/"walk.npy",data.cpu().numpy())
    np.savez(dest/"uv.npz",valid=valid,pos=pos,halo=halo,edge=np.stack(edge),start=start,chosen=chosen)
    for act in ("idle","attack","death"):
        other=load(act)
        accepted,stats[act]=align(gpu(images[:,0],torch.uint8),gpu(other,torch.uint8),anchor)
        np.save(dest/(act+".npy"),accepted.cpu().numpy())
    print(name,len(data),stats,flush=True)
    save(dest/"rays.json",dict(unit=name,fit=sha(fit/"fit.json"),source=sha(source/"data.json"),
         count=len(data),additional=stats,files={p.name:sha(p) for p in dest.glob("*.np*")}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("source","fit","output"):parser.add_argument(arg)
    parser.add_argument("names",nargs="+",choices=UNITS)
    args=parser.parse_args()
    light()
    for name in args.names:
        collect(*(output_folder(path,name) for path in (args.source,args.fit,args.output)))