"""Audit new-view proposals against every walk pixel, including silhouettes and UV margins."""
import argparse

import numpy as np

from night_review import playback
from night_worker import save,sha
from refine_action_fusion import read
from refine_cart_palette import observations,setup,chart
from refine_cart_publish import stage
from refine_cart_views import Kernels,light
from refine_source import ASSETS,PixelCentre,discover,output_folder
from refine_woodwork import CARTS


def neighbours(uv,side):
    base=np.floor(uv*(side-1)).astype(int).clip(0,side-2)
    result=np.zeros((side,side),bool)
    px,py=base.T
    for a,b in ((0,0),(0,1),(1,0),(1,1)):result[py+b,px+a]=True
    return result


def audit(folder,k,unit):
    sources=read(folder/"sources.json")
    fusion=read(folder/"fusion.json")
    if (sha(folder/"texture.npz")!=fusion["file"] or sha(unit.sheet)!=sources["files"]["walk"]["sheet"]["sha256"]
            or sha(folder/"registration.json")!=fusion["registration"]):raise ValueError("Check proposal input")
    ref=output_folder(sources["edition"],unit.name)
    info=read(ref/"colour.json")
    _,src,_=stage(info["previous"],unit.name)
    parts=setup(src)
    name=unit.name
    kind,f,u,tex=parts
    seq=PixelCentre(unit)
    track=playback(src/"walk.glb")
    rays,start=observations(seq,k,track,parts)
    if len(rays)!=info["groups"] or seq.period!=45:raise ValueError("Check original visibility")
    codes=chart(kind,f,u,len(tex),start)
    with np.load(folder/"texture.npz") as cached:
        if start!=int(cached["start"]):raise ValueError("Check atlas boundaries")
        candidates=cached["locations"]
        directions=cached["sites"][:,0]
    side=len(codes)
    seen=neighbours(rays[:,:2],side)
    xy=np.rint(candidates*(side-1)).astype(int).clip(0,side-1)
    def count(keep):
        pos=np.unique(np.column_stack([xy[keep],directions[keep]]),axis=0)
        x,y=pos[:,:2].T
        views=np.zeros_like(codes,int)
        np.add.at(views,(y,x),1)
        selected=(views>0)&(codes>1)
        more=selected&~seen
        return dict(rays=int(keep.sum()),texels=int(selected.sum()),unseen=int(more.sum()),
                    confirmed=int((more&(views>1)).sum()),by_material=np.bincount(codes[more],minlength=7).tolist())
    info=dict(source=sha(folder/"fusion.json"),walk_groups=len(rays),all=count(directions>=0),
              training=count(directions%4!=2))
    save(folder/"coverage.json",info)
    print(name,info,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("edition")
    parser.add_argument("names",nargs="+",choices=tuple(CARTS))
    args=parser.parse_args()
    light()
    k=Kernels()
    units=discover(ASSETS)
    for name in args.names:audit(output_folder(args.edition,name),k,units[name])