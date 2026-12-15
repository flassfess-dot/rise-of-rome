"""Audit mutually inconsistent source silhouettes separately from reconstruction errors."""
import argparse
import os
import numpy as np
from scipy.ndimage import maximum_filter
import torch

from night_worker import save,throttle
from refine_contours import Kernels,gpu
from refine_source import PixelCentre,ASSETS,ROOT,discover


def conflicts(k,cameras,masks,views,radius,footprint=False):
    """Minimum incompatible directions along each source ray, allowing one pixel.

    For unit orthographic cameras, a half-pixel square and half a depth
    step project at most sqrt(3)/2 px away from the sample on either axis.
    One extra pixel in all directions bounds those rounding differences.
    """
    count,s,w=masks.shape
    if w!=s or cameras.shape!=(count,3,4) or radius<=0:
        raise ValueError("Invalid source geometry")
    selected=np.zeros(count,dtype=bool)
    selected[list(views)]=True
    rays=np.argwhere(masks&selected[:,None,None])
    if not len(rays):return rays,np.empty(0,np.int32)
    if footprint:
        basis=cameras[:,:,:3]
        if not np.allclose(basis@basis.transpose(0,2,1),np.eye(3),atol=.00001):
            raise ValueError("This bound requires orthonormal cameras")
    width=5 if footprint else 3
    padded=maximum_filter(masks,size=(1,width,width),mode="constant")
    verdict=torch.empty(len(rays),dtype=torch.int32,device="cuda")
    k.call("ray_conflict",128*len(rays),1,1,gpu(rays,torch.int32),gpu(cameras),
           gpu(padded,torch.int32),verdict,len(rays),s,radius,count)
    return rays,verdict.cpu().numpy()


def audit(k,unit,views):
    s=PixelCentre(unit)
    o=s.orbit
    cameras=np.stack([np.column_stack([o.basis(d,30),[*o.anchor,0]]) for d in range(32)])
    radius=int(np.ceil(np.linalg.norm(np.maximum(np.abs(o.volume_min),np.abs(o.volume_max)))))+2
    rows=[]
    for p in range(s.period):
        rays,verdict=conflicts(k,cameras,s.masks(p)>127,views,radius)
        for d in views:
            values=verdict[rays[:,0]==d]
            hist=np.bincount(values,minlength=32)
            rows.append(dict(direction=d,phase=p,pixels=len(values),histogram=hist.tolist(),
                             conflict_3=int(hist[3:].sum()),conflict_6=int(hist[6:].sum())))
    worst=max(rows,key=lambda a:a["conflict_3"]/max(1,a["pixels"]))
    result=dict(name=unit.name,registration=s.manifest(),radius=radius,views=views,
                tolerance_px=1,worst=worst,samples=rows)
    save(ROOT/"consistency"/(unit.name+".json"),result)
    print(unit.name,worst["direction"],worst["phase"]+1,worst["pixels"],
          worst["conflict_3"],worst["conflict_6"],flush=True)


if __name__=="__main__":
    device=os.environ.get("CUDA_VISIBLE_DEVICES")
    throttle(2)
    if device is None:os.environ.pop("CUDA_VISIBLE_DEVICES",None)
    else:os.environ["CUDA_VISIBLE_DEVICES"]=device
    parser=argparse.ArgumentParser()
    parser.add_argument("names",nargs="+")
    parser.add_argument("--views",nargs="+",type=int,choices=range(32),default=[0,1,16,31])
    args=parser.parse_args()
    (ROOT/"consistency").mkdir(parents=True,exist_ok=True)
    units=discover(ASSETS)
    k=Kernels()
    for name in args.names:
        audit(k,units[name],list(dict.fromkeys(args.views)))