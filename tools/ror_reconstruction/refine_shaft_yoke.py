"""Fit the yoke on the horse against the independent poles. Keep the yoke on horse bones."""
import argparse
import shutil
import numpy as np
from scipy.spatial import cKDTree
import trimesh

from night_worker import save,sha
from refine_action_bundle import checked
from refine_cart_views import Kernels,light,gpu
from refine_coach_fix import untangle
from refine_coach_archer import pose
from refine_fit import Skin
from refine_pitch_fit import evaluate
from refine_source import output_folder
from refine_stance import ease
from refine_subframe import affine
from refine_waist_sources import UNITS


def collar(xyz,tag):
    """Meet each new pole from inside the yoke. Do not copy pole weights onto the horse."""
    out=xyz.copy()
    # Follow the harness. Only the width of the boss changes, leaving a moving joint.
    for s in (-1,1):
        ids=np.flatnonzero((tag=="Horse")&(s*xyz[0,:,0]>15.)&(abs(xyz[0,:,1]+118.)<21.)&(abs(xyz[0,:,2]-118.)<24.))
        x,y,z=xyz[0,ids].T
        gap=z-(70.-y*.391)
        strength=ease((13.5-np.abs(y+118.))/10.)*ease((11.-np.abs(gap))/8.)
        strength*=ease((s*x-17.)/9.)
        out[:,ids,0]=xyz[:,ids,0]+s*strength*(1.24 if s<0 else 4.81)
    return out


def measure(xyz,tag):
    results=[]
    for i,ids in enumerate(np.flatnonzero(tag=="Shaft")[:604].reshape(2,302)):
        pole=xyz[:,ids[-86:]]
        yoke=xyz[:,(tag=="Horse")&(abs(xyz[0,:,1]+118.)<32)&(xyz[0,:,2]>75)]
        d=np.array([cKDTree(p).query(r)[0].min() for p,r in zip(yoke,pole,strict=True)])
        results.append(d.tolist())
    return results


def run(src,dest):
    info=checked(src,"fit.json")
    with np.load(src/"surface.npz") as p:m=trimesh.Trimesh(p["v"],p["f"],process=False)
    with np.load(src/"correction.npz") as p:pack=dict(p)
    tag=np.load(src/"parts.npz")["tag"]
    sk=Skin.load(src/"skin.npz")
    if not info["final"] or not info["through"]:raise ValueError("Check input")
    start=measure(np.concatenate([m.vertices[None],pack["points"]]),tag)
    v,q=pose(m.vertices.copy(),tag,sk,pack,pack["shape"].copy(),collar)
    x,y,z=m.vertices.T
    act=(tag=="Horse")&(abs(y+118.)<32.)&(z>86.)&(abs(x)>11.)
    m=trimesh.Trimesh(v,m.faces,process=False)
    m,q,turns,times,proof=untangle(Kernels(),m,sk,q,act)
    pts=evaluate(affine(sk,1),gpu(m.vertices),gpu(pack["weights"]),gpu(q)).cpu().numpy()
    if abs(pts[:,~act]-pack["points"][:,~act]).max()>.001:raise ValueError("Moved the frame or driver")
    end=measure(np.concatenate([m.vertices[None],pts]),tag)
    print("yoke",np.max(start,1),np.max(end,1),flush=True)
    if np.max(end)>1.65:raise ValueError("Check couplers")
    info.update(yoke=sha(src/"fit.json"),reach=[start,end],proof=proof,verify=times,history=turns)
    dest.mkdir(exist_ok=False,parents=True)
    for f in ("parts.npz","skin.npz"):shutil.copyfile(src/f,dest/f)
    np.savez(dest/"surface.npz",v=m.vertices,f=m.faces)
    np.savez(dest/"correction.npz",**dict(pack,points=pts,shape=q,base=m.vertices))
    save(dest/"fit.json",dict(info,files={p.name:sha(p) for p in dest.iterdir()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("src","output"):parser.add_argument(arg)
    args=parser.parse_args()
    light()
    run(output_folder(args.src,UNITS[0]),output_folder(args.output,UNITS[0]))