"""Recheck GPU broad-phase reports on the entire exported rig at sub-frame times."""
import argparse
import numpy as np
import trimesh

from night_worker import sha,save
from refine_action_bundle import checked
from refine_cart_views import Kernels,light
from refine_correct import schedule
from refine_impact import sweep,at_times
from refine_rim_fit import read
from refine_silhouette_basis import separating_margin
from refine_source import output_folder


def gaps(v,tri,sk,shape,hits):
    # Evaluate both faces at the reported fraction of a phase, plus the eight
    # neighbouring 1/1024 samples in each direction including the loop boundary.
    weights=schedule(45,len(shape),1024)
    for start in range(0,len(hits),20):
        row=hits[start:start+20]
        times=(8*row[:,0,None]+np.arange(-8,9))%(45*1024)
        ids=np.repeat(tri[row[:,1:]].reshape(-1,6),17,axis=0)
        t=times.ravel()
        mat=at_times(sk,t,1024).astype(float)
        field=(mat[np.arange(len(t))[:,None,None],sk.ids[ids]]*sk.weights[ids][...,None,None]).sum(2)
        points=v[ids]+np.einsum("nk,knvc->nvc",weights[t],shape[:,ids])
        p=(field[...,:3]@points[...,None])[...,0]+field[...,3]
        yield separating_margin(p[:,:3],p[:,3:]).reshape(-1,17)


def inspect(k,src,dest):
    checked(src,"result.json")
    pack,f,tag,sk=read(src)
    m=trimesh.Trimesh(pack["base"],f,process=False)
    hits=sweep(k,m,sk,pack["shape"],128)
    wheel=np.char.startswith(tag,"Wheel.")
    if wheel[f[hits[:,1:]]].any():raise ValueError("Check rotating wheels")
    near=None
    if len(hits):
        margin=np.vstack(list(gaps(m.vertices,f,sk,pack["shape"],hits)))
        near=float(margin.min())
        print(src.name,len(hits),near,tag[f[hits[margin.min(1)<=0,1:],0]][:6],flush=True)
        if not (margin>0.).all():raise ValueError("Unresolved separation")
    dest.mkdir(exist_ok=False,parents=True)
    save(dest/"audit.json",dict(source=sha(src/"result.json"),sampled=5760,signals=len(hits),
         narrow=len(hits)*17,minimum=near,wheel_hits=0,files={}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("rig")
    parser.add_argument("dest")
    parser.add_argument("names",nargs="+")
    args=parser.parse_args()
    light()
    k=Kernels()
    for name in args.names:inspect(k,output_folder(args.rig,name),output_folder(args.dest,name))