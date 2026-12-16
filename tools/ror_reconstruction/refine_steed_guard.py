"""Recover local clearance when GLB import consumes the separation of two close surfaces."""
import argparse
import numpy as np
import torch

from night_worker import save,sha
from refine_action_bundle import checked
from refine_cart_views import Kernels,light,gpu
from refine_contact import detect
from refine_guard_correct import soften
from refine_passenger_fit import Passenger,check,reach,secure,smooth_time,bound
from refine_rim_fit import read
from refine_silhouette_basis import separating_margin
from refine_source import output_folder,discover,ASSETS,PixelCentre


def near_triangles(k,vertices,f,tolerance):
    hits=detect(k,gpu(vertices),gpu(f,torch.int32)).cpu().numpy()
    if not len(hits):return hits
    pts=vertices[hits[:,0,None,None],f[hits[:,1:]]].astype(float)
    margins=separating_margin(pts[:,0],pts[:,1])
    return hits[margins<tolerance]


def guard(model,out,cap):
    rec=checked(model,"actors.json")
    name=model.name
    src=output_folder(rec["parent"],name)
    rig=output_folder(rec["rig"],name)
    info=checked(rig,"result.json")
    if (not rec.get("horse") or rec["source"]!=sha(rig/"result.json")
            or info["source"]!=sha(src/"result.json")):raise ValueError("Check rig")
    pack,f,tag,sk=read(src)
    k=Kernels()
    hits=near_triangles(k,np.load(model/"blender.npy"),f,.001)
    if not len(hits):raise ValueError("No narrow pairs")
    seq=PixelCentre(discover(ASSETS)[name])
    a=Passenger(k,src,seq,pack,f,tag,sk,horse=True)
    mask=a.mask
    verts=np.unique(f[hits[:,1:]])
    hold=torch.zeros(a.n,dtype=torch.bool,device=a.v.device)
    hold[a.invert[gpu(verts[mask[verts]],torch.long)]]=True
    if not hold.any():raise ValueError("Contact away from the horse")
    original=pack["shape"][:,mask]
    current=np.load(rig/"correction.npz")["shape"][:,mask]
    d=gpu(current-original)
    live=reach(a,seq)
    # Restore a small ring of neighbours as well, at every control time.
    falloff=((soften(a.faces.long(),hold,10)-.2)/.8).clamp(0,1)
    strength=live*falloff
    budget=cap*strength[None,:,None]
    t=d*falloff[None,:,None]
    t,_=secure(a,smooth_time(a,bound(t,budget),budget,10),(strength>0).int(),budget,initial=72)
    s=check(a,t)
    print("local protection",hits[:8],int((falloff==0).sum()),s,flush=True)
    if t[:,hold].abs().max() or s["worst"]<1 or s["acc"]>.6:raise ValueError("Check protected patches")
    out.mkdir(exist_ok=False,parents=True)
    np.save(out/"delta.npy",t.cpu().numpy())
    save(out/"guard.json",dict(source=sha(model/"actors.json"),pairs=hits.tolist(),
         files={"delta.npy":sha(out/"delta.npy")}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("dest")
    parser.add_argument("unit")
    parser.add_argument("--cap",type=float,default=3.1)
    args=parser.parse_args()
    light()
    guard(output_folder(args.model,args.unit),output_folder(args.dest,args.unit),args.cap)