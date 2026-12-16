"""Bounded integer refinement of a bilinear texture atlas using its visible samples."""
import numpy as np
import torch


@torch.no_grad()
def integer_fit(start,rays,mutable,original,limit,passes=2):
    """Update non-adjacent texels together, holding the other three neighbours fixed.

    Each bilinear footprint has exactly one entry from each of four parity classes.
    Count changes of the rounded RGB error. A tie always keeps the current value.
    """
    s=len(start)
    if start.shape!=(s,s,3) or s<2 or original.shape!=start.shape or mutable.shape!=(s,s):
        raise ValueError("Check texture size")
    if len(rays)==0 or not 1<=passes<=4 or limit<1:raise ValueError("Check samples")
    def vector(v):return torch.as_tensor(np.asarray(v).copy(),device=rays.device,dtype=torch.float32).view(-1,3)
    tex=vector(start)
    raw=vector(original)
    if (tex-raw).abs().max()>limit:raise ValueError("Initial colours exceed the budget")
    open_=torch.as_tensor(mutable,device=rays.device).view(-1,1)
    lo=torch.maximum((raw-limit).clamp_min(0),tex-2.)
    hi=torch.minimum((raw+limit).clamp_max(255),tex+2.)
    lo=torch.where(open_,lo,tex)
    hi=torch.where(open_,hi,tex)
    samples=[]
    for part in rays.split(280000):
        pos=(part[:,:2]*(s-1)).clamp(0,s-1)
        ij=pos.floor().long().clamp_max(s-2)
        x,y=(pos-ij).unbind(1)
        origin=ij[:,1]*s+ij[:,0]
        ids=torch.stack((origin,origin+1,origin+s,origin+s+1),1)
        parity=((ij[:,0]&1)+2*(ij[:,1]&1))[:,None]
        order=parity^torch.arange(4,device=rays.device)[None]
        w=torch.stack(((1-x)*(1-y),x*(1-y),(1-x)*y,x*y),1)
        samples.append((torch.gather(ids,1,order),torch.gather(w,1,order),part[:,2:5]))
    for turn in range(passes):
        for slot in ((0,3,1,2) if turn%2==0 else (2,1,3,0)):
            inc=torch.zeros_like(tex)
            dec=torch.zeros_like(tex)
            for ids,w,ref in samples:
                t=(tex[ids]*w[:,:,None]).sum(1)+.5
                dist=(t.floor()-ref).abs()
                move=w[:,slot:slot+1]
                inc.index_add_(0,ids[:,slot],dist-((t+move).floor()-ref).abs())
                dec.index_add_(0,ids[:,slot],dist-((t-move).floor()-ref).abs())
            inc.clamp_min_(0.)
            dec.clamp_min_(0.)
            inc.masked_fill_(tex>=hi,0.)
            dec.masked_fill_(tex<=lo,0.)
            tex+=(inc>dec).float()-(dec>inc).float()
    result=tex.cpu().numpy().reshape(s,s,3).astype(np.uint8)
    if (not np.array_equal(start[~mutable],result[~mutable]) or
            np.max(abs(original.astype(int)-result))>limit or np.max(abs(start.astype(int)-result))>2):raise ValueError("Exceeded polishing limits")
    return result