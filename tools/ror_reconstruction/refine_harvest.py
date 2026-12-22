"""Prepare the three walk clips and match the occluded basket in a shared local frame."""
import argparse
import numpy as np
import torch
import trimesh

from night_worker import save,sha
from refine_action_bundle import checked
from refine_carried import SUPPORTED as names
from refine_cart_views import Kernels,light,gpu,project
from refine_contours import Silhouettes
from refine_fit import Skin
from refine_guard_correct import guard
from refine_impact import sweep
from refine_orchard import field,centers
from refine_reed import Carried,optimize,tune,refresh,glide,grip
from refine_silhouette_fit import editable,read,bound,metric,length
from refine_silhouette_gallery import inputs
from refine_subframe import affine
from refine_contact import detect
from refine_pilot_fit import acc,lower_radii
from refine_source import output_folder,discover,ASSETS,PixelCentre


def row(n):
    rec=inputs("combined1068")[0]["models"][n]
    src=output_folder(rec["version"],n)
    if sha(src/"result.json")!=rec["checked"] or sha(src/"walk.glb")!=rec["digest"]:
        raise ValueError("Check prior movement")
    return src


def unitinfo(n):
    src=row(n)
    rec=checked(src,"result.json")
    path=output_folder(rec["rig"],n)
    sk=Skin.load(path/"skin.npz")
    with np.load(src/"correction.npz") as p:pack=dict(p)
    meta=read(src/"basket.json")
    body=meta["body_vertices"];offset=meta["body_faces"]
    with np.load(path/"surface.npz") as p:f=p["f"]
    return src,pack,sk,f,body,offset,meta

def split_item(sk,f):
    item=sk.ids[:,0]==sk.names.index("Basket.Shell")
    ids=np.flatnonzero(item)
    keep=item[f].all(1)
    if len(ids)!=2600 or not np.array_equal(item[f].any(1),keep):raise ValueError("Check shell")
    return ids,np.flatnonzero(keep),np.searchsorted(ids,f[keep])


def ready(n,tag):
    seq=PixelCentre(discover(ASSETS)[n])
    src,p,s,f,m,e,meta=unitinfo(n)
    ii,ff,fi=split_item(s,f)
    old=output_folder(tag,n)
    shell=np.load(old/"shell.npz")["v"]
    v=p['base'].copy()
    v[ii]=shell
    mesh=trimesh.Trimesh(v,f,process=False)
    pts=p['points'].copy()
    pts[:,ii]=(shell-s.joints[-1])@s.world[:,-1].transpose(0,2,1)+s.pos[:,-1,None]
    live=editable(v,pts,p['shape'])
    hand=((s.ids==s.names.index("Basket"))*s.weights).sum(1)>.75
    live[hand]=False
    if live[ii].any() or not np.array_equal(p["weights"],np.eye(seq.period)):raise ValueError("Unexpected morph track")
    return seq,src,p,s,mesh,pts,ii,ff,live
def show(z,src):
    prev=np.array(read(src/"scores.json")["values"])[:,:,1,0].T
    print(np.round([z.mean(),z.min(),(z<.99).sum(),(z<=prev-.0001).sum(),(z-prev).min()],7),flush=True)
def tick(x):print(x,flush=True)




def collect(k,n,seq,dest):
    src,p,s,f,m,e,meta=unitinfo(n)
    ii,ff,fi=split_item(s,f)
    o=seq.orbit
    size=o.canvas_size
    width=152
    tt=seq.period
    xyz=p["points"]
    q=xyz[:,ii]
    xyz0=p["base"][ii]
    R=s.world[:,-1]
    C=s.pos[:,-1]
    anchor=s.joints[-1]
    assert np.abs((xyz0-anchor)@R.transpose(0,2,1)+C[:,None]-q).max()<.001
    base=np.array([o.basis(d,30) for d in range(32)])
    cam=np.concatenate([base,np.tile([*o.anchor,0.],(32,1))[:,:,None]],axis=2)
    mid=q.mean((0,1))
    xy=cam@np.r_[mid,1.]
    origin=np.rint(xy[:,:2]-width*.5).astype(int).clip(0,size-width)
    local=cam.copy();local[:,:2,3]-=origin
    f0=torch.as_tensor(np.delete(f,ff,axis=0),device='cuda',dtype=torch.int32)
    camera=gpu(cam)
    rows=[]
    pixels=[]
    offset=[]
    r=torch.arange(width,device='cuda')
    i=torch.arange(32,device='cuda')[:,None,None]
    x=gpu(origin[:,0],torch.long)[:,None,None]+r[None,None,:]
    y=gpu(origin[:,1],torch.long)[:,None,None]+r[None,:,None]
    for t in range(0,tt,5):
        _,buf=project(k,gpu(xyz[t:t+5]),f0,camera,size)
        visible=buf!=0
        reference=np.array([[np.array(seq.frame(d,j)) for d in range(32)] for j in range(t,t+5)])
        truth=gpu(reference[:,:,:,:,3].copy()>127,torch.bool)
        hit=(visible&truth).sum((2,3))
        union=(visible|truth).sum((2,3))
        rows.append(visible[:,i,y,x].cpu().numpy())
        pixels.append(np.stack([reference[:,d,oy:oy+width,ox:ox+width] for d,(ox,oy) in enumerate(origin)],axis=1))
        offset.append(torch.stack([hit,union],2).cpu().numpy())
    masks=np.vstack(rows)
    crops=np.vstack(pixels)
    hit,union=np.moveaxis(np.vstack(offset),-1,0)
    vv,buf=project(k,gpu(q.copy()),gpu(fi,torch.int32),gpu(local),width)
    print(n,size,np.array(o.anchor),vv[...,:2].min().item(),vv[...,:2].max().item(),flush=True)
    mask=buf.cpu().numpy()!=0
    target=crops[:,:,:,:,3]>127
    covered=mask&~masks
    get=(target&covered).sum((2,3))
    spill=(~target&covered).sum((2,3))
    actual=(hit+get)/(union+spill)
    baseline=np.array(read(src/"scores.json")["values"])[:,:,1,0].T
    if abs(actual-baseline).max()>.001:raise ValueError("Check crop")
    dest.mkdir(parents=True,exist_ok=False)
    np.savez(dest/"data.npz",q=q,mask=mask,target=target,body=masks,hit=hit,union=union,v=xyz0,f=fi,R=R,C=C,anchor=anchor,cam=local,origin=origin,score=baseline,points=xyz,base=p["base"],ii=ii,ff=ff,full=f)
    np.save(dest/"source.npy",crops)
    save(dest/"data.json",dict(version=src.parent.name,source=sha(src/"result.json"),sheet=sha(seq.unit.sheet),files={f:sha(dest/f) for f in ("data.npz","source.npy")}))
    return


@torch.no_grad()
def focus(model,mesh,s,prior,live,target,steps=165,radius=.19,goal=.99027):
    x=gpu(mesh.vertices)
    field=affine(s,1)
    mat=field[...,:3].contiguous()
    ref=((mat@x[None,:,:,None])[...,0]+field[...,3]).contiguous()
    seed=gpu(prior)
    pts=(ref+(mat@seed[...,None])[...,0]).contiguous()
    _,baseline=model.forces(pts,per_view=True)
    desired=torch.maximum(gpu(target),torch.full_like(baseline,goal))
    t=torch.where((baseline<desired).any(1))[0]
    print('weak',len(t),int((baseline<.99).sum()),float(baseline.min()),flush=True)
    if not len(t):return prior.copy()
    init=seed[t].contiguous()
    norm=length(seed).amax(0,keepdim=True)
    cap=torch.maximum(norm,.28+.72*((ref[:,:,2:3]-ref[:,:,2:3].amin(1,keepdim=True)).amin(0,keepdim=True)/4.).clamp(0,1))
    budget=torch.full_like(init[:,:,:1],radius)
    budget[:,gpu(~live,torch.bool)]=0
    active=gpu(live,torch.int32)
    a=mat[t].contiguous()
    b=ref[t].contiguous()
    old=x.expand_as(init).contiguous()
    def clip(q):return init+bound(bound(q,cap)-init,budget)
    def pose(q):return (b+(a@q[...,None])[...,0]).contiguous()
    def local(q):return (a.transpose(-1,-2)@q[...,None])[...,0]
    def cost(z):
        dif=(desired[t]-z).relu()
        return dif.sum(1)+dif.amax(1)*.52-.009*z.mean(1)
    best=init.clone()
    cur=init.clone()
    merit=cost(baseline[t])
    sdf=model.sdf[t].contiguous()
    prio=torch.ones_like(merit[:,None]).expand(-1,32).contiguous()
    offsets=pts-ref
    for i in range(steps+1):
        frac=i/steps
        if not i%12:
            hits=detect(model.k,pose(cur),model.faces)
            lower_radii(budget,cur-init,model.faces,hits,1,.48)
            cur=clip(cur)
        xyz=pose(cur)
        g,z=model._slice(xyz,1.3,model.cams,sdf,2.4+1.6*(1.-(1.-frac)**1.85),prio)
        rank=cost(z)
        keep=rank<merit
        if keep.any():
            best[keep]=cur[keep]
            merit[keep]=rank[keep]
        if i%80==0 or i==steps:
            print("focus",i,int((z<.99).sum()),float(z.min()),float(merit.max()),flush=True)
        if i==steps:break
        prio=.7*prio+.3*(.5+((desired[t]+.00003-z)*163000.).clamp(0.,145.))
        g=local(g)
        step=.0064*(1-frac)**1.8+.00016
        cur=clip(cur-step*g/length(g).clamp_min(.0035))
        for _ in range(2):
            xyz=pose(cur)
            offsets[t]=xyz-b
            d=acc(offsets)
            force=metric(model,b,b,xyz,active,False)-.153*acc(d-bound(d,.596))[t]
            cur+=bound(metric(model,x,old,x+cur,active,True),.045)
            cur=clip(cur+bound(local(force),.045))
    seed[t]=best
    return seed.cpu().numpy()


def attempt(n,label,dest,steps,ancestor=None):
    seq,src,p,s,mesh,pts,ii,ff,live=ready(n,label)
    m=Silhouettes(seq,30,mesh)
    floor=np.array(read(src/"scores.json")["values"])[:,:,1,0].T
    prior=np.load(ancestor/"fit.npz")["q"] if ancestor else p["shape"]
    print(n,flush=True)
    q=focus(m,mesh,s,prior,live,floor+.00015,steps)
    dest.mkdir(parents=True,exist_ok=False)
    np.savez(dest/"raw.npz",q=q)
    q,xyz,checks=guard(mesh,s,q,tick,gradual=True,pinned=~live,reference=prior,keywise=True)
    assert np.array_equal(q[:,~live],p["shape"][:,~live])
    new=m.forces(gpu(xyz),per_view=True)[1].cpu().numpy()
    np.savez(dest/"fit.npz",q=q,points=xyz,score=new,live=live)
    save(dest/"passes.json",checks)
    show(new,src)
    hits=sweep(m.k,mesh,s,q,128,keywise=True)
    print("collisions",len(hits),hits[:6].tolist(),flush=True)
    np.save(dest/"sweep.npy",hits)



def boost(n,label,initial,shifts,dest):
    seq,src,p,s,m,pts,ii,ff,live=ready(n,label)
    model=Silhouettes(seq,30,m)
    floor=np.array(read(src/"scores.json")["values"])[:,:,1,0].T
    prior=np.load(initial/"fit.npz")["q"]
    delta=np.load(shifts/"delta.npz")["world"]
    prior[:,ii]=delta[:,None,:]@s.world[:,-1]
    print(n,flush=True)
    prev=model.forces(gpu((np.load(initial/"fit.npz")["points"])),per_view=True)[1]
    target=np.maximum(floor+.00015,prev.cpu().numpy().clip(max=.9901)-.00008)
    q=focus(model,m,s,prior,live,target,220,radius=.32,goal=.99012)
    dest.mkdir(parents=True,exist_ok=False)
    np.savez(dest/"raw.npz",q=q)
    q,xyz,checks=guard(m,s,q,tick,gradual=True,pinned=~live,reference=prior,keywise=True)
    assert np.array_equal(q[:,~live],prior[:,~live])
    new=model.forces(gpu(xyz),per_view=True)[1].cpu().numpy()
    np.savez(dest/"fit.npz",q=q,points=xyz,score=new,live=live)
    save(dest/"passes.json",checks)
    show(new,src)
    print("still weak",np.argwhere(new<.99).tolist(),flush=True)


PUBLISHED=("produce_v1444","willow_v1499","lift_v1500","glide_v1504","sprig_v1505")


def stages(prefix):
    return PUBLISHED if prefix=="published" else tuple(prefix+"_"+key.split("_")[0] for key in PUBLISHED)


def generate(prefix):
    if prefix=="published":raise ValueError("Choose new stage names")
    crops,shell,initial,shifts,extra=stages(prefix)
    k=Kernels()
    for n in names:
        seq=PixelCentre(discover(ASSETS)[n])
        dest=output_folder(crops,n)
        collect(k,n,seq,dest)
        with np.load(dest/"data.npz") as data:
            model=Carried(k,data)
            v,z=tune(model,optimize(model)[0])
            dst=output_folder(shell,n)
            dst.mkdir(parents=True,exist_ok=False)
            np.savez(dst/"shell.npz",v=v.cpu().numpy(),score=z.cpu().numpy())
            lift=output_folder(initial,n)
            attempt(n,shell,lift,180)
            refresh(model,data,seq,np.load(lift/"fit.npz")["points"])
            delta,score=glide(model,v)
            dst=output_folder(shifts,n)
            dst.mkdir(parents=True,exist_ok=False)
            np.savez(dst/"delta.npz",world=delta,score=score)
            del model
        if n=="villager_farmer_carry":boost(n,shell,lift,dst,output_folder(extra,n))


def current(n,k,labels):
    crops,shell,initial,shifts,extra=labels
    seq,src,p,s,m,pts,ii,ff,live=ready(n,shell)
    pred=checked(output_folder(crops,n),"data.json")
    if pred["source"]!=sha(src/"result.json") or pred["sheet"]!=sha(seq.unit.sheet):
        raise ValueError("Original crop mismatch")
    fit=dict(np.load(output_folder(initial,n)/"fit.npz"))
    d=np.load(output_folder(shifts,n)/"delta.npz")
    fit['q'][:,ii]=d["world"][:,None,:]@s.world[:,-1]
    if n=="villager_farmer_carry":
        fit=dict(np.load(output_folder(extra,n)/"fit.npz"))
        # Blender found a near-tangent fold at the hem on key 7. Restore
        # the previous checked position in a small area around that fold.
        border=np.array([1976,1977,1979,17495,17498,17499])
        if np.max(abs(p["base"][border]-[3.8,7.1,47.]))>1.3:raise ValueError("Check prior topology")
        area=np.unique(m.faces[np.isin(m.faces,border).any(1)])
        for label,field in (("q","shape"),("points","points")):
            fit[label][6,area]=p[field][6,area]
    m=grip(k,m,p,ii,ff)
    fit["points"][:,ii]=(m.vertices[ii]+fit["q"][:,ii]-s.joints[-1])@s.world[:,-1].transpose(0,2,1)+s.pos[:,-1,None]
    return seq,src,p,s,m,ii,fit


def cues(k,labels):
    seq,src,p,s,m,_,ii,ff,_=ready("villager_forager_carry",labels[1])
    points=np.load(output_folder(labels[2],src.name)/"fit.npz")["points"]
    a,b=[output_folder(labels[0],n) for n in ("villager_forager_carry","villager_forager")]
    for parent in (a,b):checked(parent,"data.json")
    cam=np.load(a/"data.npz")["cam"]
    if not np.array_equal(cam,np.load(b/"data.npz")["cam"]):raise ValueError("Unaligned reference")
    d=field(k,m,points,np.load(a/"source.npy",mmap_mode="r"),
            np.load(b/"source.npy",mmap_mode="r"),cam,s)
    return centers(d['org'],d['line'],d['rgb'],abs(d['rgb']-d['original']).mean(1))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prefix")
    light()
    generate(cli.parse_args().prefix)