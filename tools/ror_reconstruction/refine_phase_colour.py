"""Fit one shared RGB atlas to the game colours and their changes between poses."""
import numpy as np
import torch

from refine_contours import Kernels,gpu


def validate(rays,links,start,reference,allow,weight,passes,limit):
    s=len(start)
    if (start.shape!=(s,s,3) or s<2 or reference.shape!=start.shape or allow.shape!=(s,s)
            or start.dtype!=np.uint8 or reference.dtype!=np.uint8 or allow.dtype!=bool
            or not 1<=passes<=240 or not 0<=weight<=2. or not 1<=limit<=85
            or not np.array_equal(start[~allow],reference[~allow])
            or np.max(abs(start.astype(int)-reference))>limit):
        raise ValueError("Check atlas and protected area")
    if (not len(rays) or rays.shape!=(len(rays),5) or links.shape!=(len(rays),2)
            or links.dtype!=torch.int32 or rays.dtype!=torch.float32 or not rays.is_cuda
            or links.device!=rays.device or links.min() < -1 or links.max()>=len(rays)
            or not torch.isfinite(rays).all()):
        raise ValueError("Invalid temporal rays")


def errors(k,rays,tex):
    error=torch.empty((len(rays),3),device=rays.device)
    k.call("phase_colour_error",len(rays),1,1,rays,tex,error,len(rays),len(tex))
    return error


@torch.no_grad()
def balance(k,rays,links,start,reference,allow,weight,passes=66,limit=32):
    validate(rays,links,start,reference,allow,weight,passes,limit)
    tex=gpu(start)
    base=gpu(reference)
    radius=gpu(allow)[:,:,None]*limit
    low=(base-radius).clamp_min(0.)
    high=(base+radius).clamp_max(255.)
    for it in range(passes):
        scale=.42+2.55*(1.-it/passes)**3
        error=errors(k,rays,tex)
        grad=torch.zeros_like(tex)
        count=torch.zeros_like(tex)
        k.call("phase_colour_step",len(rays),1,1,rays,links,error,grad,count,len(rays),len(tex),scale,float(weight))
        del error
        tex.add_(.97*(grad+.00045*(base-tex))/(count+.00045))
        tex.clamp_(low,high)
    out=tex.round().byte().cpu().numpy()
    if not np.array_equal(out[~allow],start[~allow]):raise ValueError("Colour escaped mask")
    return out


@torch.no_grad()
def estimate(k,rays,links,texture):
    err=errors(k,rays,gpu(texture)).round()
    total=0.
    count=0
    for i,chunk in enumerate(links.split(500000)):
        j=chunk[:,1].long()
        d=err[i*500000:i*500000+len(chunk)]-err[j]
        total+=d.abs().sum(1).masked_fill(j<0,0.).sum(dtype=torch.float64)
        count+=(j>=0).sum()
    return float(err.abs().mean()),float(total/(3*count))