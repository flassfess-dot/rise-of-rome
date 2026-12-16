"""Recover the alternating visibility of the horse through the rear opening."""
import argparse
import shutil
import numpy as np
from scipy import ndimage as ndi
import torch
import trimesh

from night_hull import native,render
from night_worker import save,sha
from refine_action_bundle import checked
from refine_cart_views import Kernels,light,gpu
from refine_coach_fix import untangle
from refine_contact import detect
from refine_fit import Skin
from refine_pitch_fit import evaluate
from refine_shaft_yoke import measure
from refine_source import ROOT,output_folder
from refine_stance import ease
from refine_subframe import affine
from refine_waist_sources import UNITS


def span(mask):
    # Reject narrow slivers outside the two inside edges of the wood.
    a,b=np.arange(42,59),np.arange(100,110)
    left=np.max(np.where(mask[:,:,a],41.5,a+.5),2)
    right=np.min(np.where(mask[:,:,b],109.5,b-.5),2)
    return np.stack([left,right],2)


def volume(cam,ref,v,tri):
    lib=native(ROOT)
    ids=np.ascontiguousarray(tri,np.int32)
    uv=np.zeros((v.shape[1],2),np.float32)
    tex=np.full((2,2,3),255,np.uint8)
    m=np.array([render(lib,t@cam[:,:3].T+cam[:,3],ids,uv,tex,160)[:,:,3]>127 for t in v])
    p=np.s_[:,54:78,39:113]
    error=np.sum((ref^m)[p],(1,2))
    common=np.sum((~ref&~m)[p])
    union=np.sum((~ref|~m)[p])
    return span(m),[float(error.mean()),float(common/max(1,union))]


def offsets(points,cam,target,predicted,allowed):
    correction=ndi.gaussian_filter(predicted-target,(1.6,2.,0.),mode=("wrap","nearest","nearest"))
    # Fit a per-side position from the lower, visible part of the window.
    # Extrapolate gently beyond the lip instead of fitting the opaque rail.
    shift=np.mean(correction[:,64:76],axis=1).clip(-5.4,5.4)
    x,y,z=points[:,allowed].transpose(2,0,1)
    row=x*cam[1,0]+y*cam[1,1]+z*cam[1,2]+cam[1,3]
    alpha=ease((y+83.)/50.)*ease((row-49.)/18.)*ease((102.-row)/23.)
    alpha*=ease((abs(x)-3.)/20.)
    side=np.where(x>0.,shift[:,0:1],shift[:,1:])
    goal=alpha*side
    # Keep the new poles clear even when the leg is at maximum excursion.
    clearance=32.4+np.maximum(0.,np.abs(z-70.05+.391*y)-4.)*.52
    extra=np.maximum(0.,clearance-abs(x))
    return np.sign(x)*np.minimum(goal*np.sign(x),extra)


def candidate(src,obs,dest,amount,draft):
    info=checked(src,"fit.json")
    with np.load(src/"surface.npz") as p:m=trimesh.Trimesh(p["v"],p["f"],process=False)
    with np.load(src/"correction.npz") as p:pack=dict(p)
    tag=np.load(src/"parts.npz")["tag"]
    sk=Skin.load(src/"skin.npz")
    if not info["final"] or "yoke" not in info:raise ValueError("Check input")
    cam=np.load(obs/"cameras.npz")["cams"][24]
    ref=np.load(obs/"walk_4.npy",mmap_mode="r")[24,:,:,:,3]>127
    predicted,before=volume(cam,ref,pack["points"],m.faces)
    x,y,z=m.vertices.T
    act=(tag=="Horse")&(y>-104.)&(z>29.)&(z<140.)
    field=affine(sk,1)
    mat=field[...,:3].cpu().numpy()[:,act].astype(float)
    q=pack["shape"].copy()
    shift=offsets(pack["points"],cam,span(ref),predicted,act)
    unit=np.linalg.inv(mat)[...,0]
    local=unit*shift[:,:,None]
    coeff=np.linalg.pinv(pack["weights"])@local.reshape(45,-1)
    k=Kernels()
    def probe(q):
        pts=evaluate(field,gpu(m.vertices),gpu(pack["weights"]),gpu(q))
        hits=detect(k,pts,gpu(m.faces,torch.int32)).cpu().numpy()
        a=pts.cpu().numpy()
        _,score=volume(cam,ref,a,m.faces)
        print("rear",before,score,"contacts",len(hits),flush=True)
        return a,score
    for a in ([.3,.55,.8,1.,1.15] if draft else [amount]):
        q[:,act]=pack["shape"][:,act]+coeff.reshape(len(q),-1,3)*a
        print("fit",a,"offset",np.quantile(shift,[0,.02,.98,1]),flush=True)
        probe(q)
    if draft:return
    m,q,turns,times,proof=untangle(k,m,sk,q,act)
    pts,after=probe(q)
    if abs(pts[:,~act]-pack["points"][:,~act]).max()>.001 or after[0]>=before[0]:
        raise ValueError("Check saddle or rear fit")
    if np.max(measure(np.concatenate([m.vertices[None],pts]),tag))>1.65:raise ValueError("Loose yoke")
    info.update(sway=sha(src/"fit.json"),amount=amount,rear=[before,after],proof=proof,
                observation=sha(obs/"walk_4.npy"),verify=times,history=turns)
    dest.mkdir(exist_ok=False,parents=True)
    for f in ("parts.npz","skin.npz"):shutil.copyfile(src/f,dest/f)
    np.savez(dest/"surface.npz",v=m.vertices,f=m.faces)
    np.savez(dest/"correction.npz",**dict(pack,points=pts,shape=q,base=m.vertices))
    save(dest/"fit.json",dict(info,files={p.name:sha(p) for p in dest.iterdir()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("src","observations","output"):parser.add_argument(arg)
    parser.add_argument("--amount",type=float,default=1.)
    parser.add_argument("--draft",action="store_true")
    args=parser.parse_args()
    light()
    candidate(*(output_folder(path,UNITS[0]) for path in (args.src,args.observations,args.output)),
              args.amount,args.draft)