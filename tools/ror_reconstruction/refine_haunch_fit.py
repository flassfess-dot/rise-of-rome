"""Fit the harness horse to its own rear window and stride, keeping the donor topology."""
import argparse
from shutil import copyfile
import numpy as np
import torch
import trimesh

from night_worker import save,sha
from refine_actor_sway import span,volume,offsets
from refine_action_bundle import checked
from refine_cart_views import Kernels,light,gpu
from refine_coach_fix import untangle
from refine_correct import schedule
from refine_fit import Skin
from refine_pitch_fit import evaluate
from refine_shaft_fit import solve
from refine_source import ASSETS,PixelCentre,discover,output_folder
from refine_subframe import affine


def lock_window(obs,mesh,sk,pack,act,amount):
    ref=np.load(obs/"walk_4.npy",mmap_mode="r")[24,:,:,:,3]>127
    cam=np.load(obs/"cameras.npz")["cams"][24]
    pts=pack["points"]
    line,score=volume(cam,ref,pts,mesh.faces)
    desired=amount*offsets(pts,cam,span(ref),line,act)
    mat=affine(sk,1).cpu().numpy()[:,act,:,:3].astype(float)
    v=np.linalg.inv(mat)[...,0]*desired[:,:,None]
    basis=pack["weights"]
    q=pack["shape"].copy()
    q[:,act]+=np.linalg.solve(basis,v.reshape(len(v),-1)).reshape(v.shape)
    p=evaluate(affine(sk,1),gpu(mesh.vertices),gpu(basis),gpu(q)).cpu().numpy()
    _,next_score=volume(cam,ref,p,mesh.faces)
    print("rear gap",score,next_score,flush=True)
    return dict(pack,shape=q,points=p),[score,next_score]


def adjust(src,obs,dest,steps,limit,amount,body=False):
    info=checked(src,"result.json")
    with np.load(src/"surface.npz") as p:m=trimesh.Trimesh(p["v"],p["f"],process=False)
    with np.load(src/"correction.npz") as p:pack=dict(p)
    tag=np.load(src/"standing.npz")["roles"]
    sk=Skin.load(src/"skin.npz")
    x,y,z=m.vertices.T
    from_donor=np.arange(len(x))>=len(x)-info["rear"]
    window=(tag=="Horse")&(y>-104.)&(z>29.)&(z<140.)
    if not np.all(tag[from_donor]=="Horse") or not np.array_equal(pack["weights"],schedule(45,45)):
        raise ValueError("Check rig")
    # The first pass only follows the two lower legs. A second, smaller
    # adjustment can include their roots, the blanket and outer rump.
    legs=from_donor&(z<70.)&(y<6.)
    if body:legs|=window
    seq=PixelCentre(discover(ASSETS)[src.name])
    delta,history,chosen=solve(seq,m,sk,pack,legs,steps,limit)
    torch.cuda.empty_cache()
    q=pack["shape"]+delta
    p=evaluate(affine(sk,1),gpu(m.vertices),gpu(pack["weights"]),gpu(q)).cpu().numpy()
    shifted,scores=lock_window(obs,m,sk,dict(pack,points=p,shape=q),window,amount)
    m,q,turns,times,proof=untangle(Kernels(),m,sk,shifted["shape"],window|legs)
    pts=evaluate(affine(sk,1),gpu(m.vertices),gpu(pack["weights"]),gpu(q)).cpu().numpy()
    if abs(pts[:,~(window|legs)]-pack["points"][:,~(window|legs)]).max()>.001:raise ValueError("Moved the frame or driver")
    dest.mkdir(exist_ok=False,parents=True)
    for file in ("skin.npz","bridge.npz","standing.npz"):copyfile(src/file,dest/file)
    np.savez(dest/"surface.npz",v=m.vertices,f=m.faces)
    np.savez(dest/"correction.npz",**dict(pack,points=pts,shape=q,base=m.vertices))
    info.update(refit=sha(src/"result.json"),history=turns,additional=times,proof=proof,window=scores,amount=amount,body=body,
                limit=limit,steps=steps,selected=chosen,fit=history,reference_window=sha(obs/"walk_4.npy"))
    save(dest/"result.json",dict(info,files={p.name:sha(p) for p in dest.iterdir()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("src","samples","dest"):parser.add_argument(arg)
    parser.add_argument("--body",action="store_true")
    parser.add_argument("--steps",type=int,default=144)
    parser.add_argument("--limit",type=float,default=5.)
    parser.add_argument("--amount",type=float,default=1.5)
    args=parser.parse_args()
    light()
    adjust(*(output_folder(path,"chariot_archer") for path in (args.src,args.samples,args.dest)),
           args.steps,args.limit,args.amount,args.body)