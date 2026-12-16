"""Track the driver's sash relative to the photographed cabin rather than the ground."""
import argparse
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import torch

from night_worker import save,sha
from refine_action_bundle import checked
from refine_action_driver import samples
from refine_cart_views import light,gpu
from refine_silhouette_fit import read
from refine_source import ASSETS,output_folder
from refine_waist_sources import UNITS,SIZE,centre
from rig_gltf import read_mesh

HELD=(2,6,10,14,18,22,26,30)


def mesh_data(src):
    with np.load(src/"correction.npz") as data:pack=dict(data)
    with np.load(src/"standing.npz") as data:role=data["roles"]
    pos,_,f,uv,tex=read_mesh(src/"walk.glb")
    error,ids=cKDTree(pack["base"]).query(pos/pack["scale"])
    if error.max()>.0004 or len(np.unique(ids))!=len(pack["base"]):raise ValueError("Check seam")
    if np.any(role[ids[f]]!=role[ids[f[:,:1]]]):raise ValueError("Group boundary mismatch")
    return pack,role,ids[f],ids


def region(v,role,name):
    x,y,z=v.T
    return (role=="Driver")&(abs(x+5.)<35.)&(y>(11. if name=="chariot_archer" else 23.))


def points(src,cams,offset):
    pack,role,f,weld=mesh_data(src)
    poses=pack["points"]
    mask=region(pack["base"],role,src.name)
    hit,depth,tri,w=samples(poses,f,role=="Driver",cams[:,:,:3],offset,SIZE)
    selected=mask[tri].all(1)
    d,y,x=np.nonzero(hit)
    c=np.einsum("ni,nij->nj",w,pack["base"][tri])
    z=c[:,2]
    band=(z>=99.)&(z<=135.)&selected
    # Stay off silhouette edges in the registration, including the near rail.
    inner=ndi.minimum_filter(hit,(1,3,3))[d,y,x]
    keys=np.flatnonzero(band&inner)
    if len(keys)<3500:raise ValueError("No visible garment")
    return tri[keys],w[keys],d[keys],np.stack([x,y],1)[keys],pack


def warped(images,xy,d,coeff):
    # coeff[T,6] consists of three displacements and a small rotation around the belt.
    # Work in the three physical axes in the bind pose.
    delta=torch.einsum("tnck,tk->tnc",xy[...,1:],coeff)
    uv=xy[...,:2,0]+delta
    grid=torch.stack([(uv[:,:,0]+.5)/SIZE,(uv[:,:,1]+.5+SIZE*d[None])/(32*SIZE)],-1)
    return torch.nn.functional.grid_sample(images,grid[:,None]*2.-1.,align_corners=False)[:,:,0].transpose(1,2)


def solve(raw,anchor,xyz,tri,w,d,xy,cams,keep,name):
    base=np.einsum("ni,nij->nj",w,xyz["base"][tri])
    current=np.einsum("ni,tnij->tnj",w,xyz["points"][:,tri])
    plane=cams[d,:2,:3]
    pred=np.einsum("nij,tnj->tni",plane,current)+cams[d,:2,3]
    if np.max(abs(pred[0]-xy))>.002:raise ValueError("Camera origin error")
    pivot=centre(name)
    pivot[2]=116.
    arm=(base-pivot)/22.
    axes=np.broadcast_to(np.eye(3),(len(arm),3,3))
    turn=np.cross(axes,arm[:,None])
    jac=plane@np.concatenate([axes,turn],1).transpose(0,2,1)
    frames=len(pred)
    # Store base coordinates in extra slots to keep the warped field aligned.
    coords=gpu(np.concatenate([pred[...,None],np.broadcast_to(jac,(frames,*jac.shape))],-1))
    index=gpu(d,torch.long)
    truth=gpu(anchor).float()
    test=gpu(keep,torch.bool)
    refs=gpu(raw.transpose(1,4,0,2,3)[:,:3]).reshape(frames,3,32*SIZE,SIZE)
    p=torch.zeros((frames,6),device=test.device,requires_grad=True)
    opt=torch.optim.Adam([p],lr=.135)
    zeros=torch.zeros_like(p)
    def score(images):
        return (warped(images,coords,index,p)-truth).abs().mean(2)
    original=score(refs).detach()
    for radius,steps in [(5,44),(3,32),(1,40)]:
        blur=torch.nn.functional.avg_pool2d(refs,radius,stride=1,padding=radius//2) if radius>1 else refs
        goal=warped(blur,coords,index,zeros)[0].detach()
        for i in range(steps):
            opt.param_groups[0]["lr"]=(.12 if radius==5 else .055 if radius==3 else .024)*(1.-.86*i/steps)
            opt.zero_grad()
            diff=warped(blur,coords,index,p)-goal
            err=(diff.square()+9.).sqrt()-3.
            robust=(err/(1.+err/38.)).mean(2)
            jerk=p.roll(1,0)+p.roll(-1,0)-2.*p
            loss=robust[:,test].mean()+.014*p.square().mean()+.11*jerk.square().mean()+.04*p[:,3:].square().mean()
            loss.backward()
            opt.step()
            with torch.no_grad():p[0].zero_()
    changed=score(refs).detach()
    metric={}
    for key,sel in (("train",test),("held",~test)):
        metric[key]=dict(count=int(sel.sum()),before=float(original[:,sel].mean()),after=float(changed[:,sel].mean()),
                         improved=int((original[:,sel].mean(1)>changed[:,sel].mean(1)).sum()))
    return p.detach().cpu().numpy(),metric


def supported(source,d,xy):
    # Score the material in every action, at each native pixel size. A later
    # completely different pose must not supply colour by frame number.
    index=read(source/"data.json")
    if sha(source/"cameras.npz")!=index["cameras"]:raise ValueError("Check projection")
    grouped={}
    reports=[]
    for row in index["sheets"]:
        key,scale=row["action"],row["scale"]
        file=source/row["crops"]
        if sha(file)!=row["sha256"] or sha(ASSETS/"SLP"/row["file"])!=row["source"]:raise ValueError("Unexpected source image")
        tile=np.load(file,mmap_mode="r")
        u,v=(xy//(4//scale)).T
        picked=tile[d,:,v,u]
        if key=="walk":grouped[scale]=picked[:,0,:3].copy()
        delta=np.abs(picked[:,:,:3].astype(np.int16)-grouped[scale][:,None]).mean(2)
        ok=(picked[:,:,3]>127)&(delta<16.)
        share=ok.mean(0)
        reports.append(dict(file=row["file"],action=key,scale=scale,count=row["images"],
                            unique=row["distinct"],close=share.tolist(),best=int(share.argmax()+1)))
    for scale in (4,2,1):
        lookup={r["action"]:r["signatures"] for r in index["sheets"] if r["scale"]==scale}
        final=[a==b for a,b in zip(lookup["death"][44::45],lookup["decay"],strict=True)]
        for report in reports:
            if report["scale"]==scale and report["action"]=="decay":
                report["repeated"]=sum(final)
    return reports


def measurement(src,source,dest):
    checked(src,"result.json")
    dest.mkdir(exist_ok=False,parents=True)
    with np.load(source/"cameras.npz") as data:cams,offset=data["cams"],data["offset"]
    tri,w,d,xy,pack=points(src,cams,offset)
    raw=np.load(source/"walk_4.npy")
    anchor=raw[d,0,xy[:,1],xy[:,0],:3]
    motion,report=solve(raw,anchor,pack,tri,w,d,xy,cams,~np.isin(d,HELD),src.name)
    if report["held"]["before"]<=report["held"]["after"]:raise ValueError("Not confirmed on eight other views")
    checks=supported(source,d,xy)
    np.savez(dest/"belt.npz",motion=motion,tri=tri,w=w,d=d,xy=xy)
    save(dest/"registration.json",dict(unit=src.name,source=sha(src/"result.json"),atlas=sha(source/"data.json"),
         scores=report,cameras=list(HELD),evidence=checks,files={"belt.npz":sha(dest/"belt.npz")}))
    print(src.name,report,[(r["action"],r["best"],round(max(r["close"]),3),r.get("repeated")) for r in checks if r["scale"]==4],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("src","observations","output"):parser.add_argument(arg)
    parser.add_argument("names",nargs="+",choices=UNITS)
    args=parser.parse_args()
    light()
    for name in args.names:
        measurement(*(output_folder(path,name) for path in (args.src,args.observations,args.output)))