"""Audit only visible UV samples. Preserve the edge contrast supported by the game frames."""
import numpy as np
import torch
from torch.nn import functional as F

from refine_color import projected_samples,TemporalLinks,sample_indices
from refine_contours import gpu
from refine_robe_linen import predict,recover


class DetailLinks(TemporalLinks):
    def __init__(self):
        super().__init__()
        self.next_x=[]
        self.next_y=[]

    def append(self,valid,count):
        super().append(valid,count)
        # No wrapping at image edges or between directions. Holes sever all links.
        x=F.pad(self.last[:,:,1:],(0,1),value=-1)
        y=F.pad(self.last[:,1:,:],(0,0,0,1),value=-1)
        self.next_x.append(x[valid])
        self.next_y.append(y[valid])

    def close(self):
        time=super().close()[:,1]
        return torch.stack([time,torch.cat(self.next_x),torch.cat(self.next_y)],1).contiguous()


def observe(seq,angle,data):
    rays,_,links=projected_samples(seq,angle,*data[:4],seq.period,seq.period*32*seq.orbit.canvas_size**2,
                                   temporal=DetailLinks())
    return rays,links


def quality(colour,rays,links,chunk=740000):
    # Compare temporal derivatives where source pixels stay almost constant.
    # Measure edge contrast along the original RGB vector. Uncorrelated noise
    # cannot increase a contrast estimate just by adding high frequencies.
    tex=gpu(colour) if isinstance(colour,np.ndarray) else colour
    n=len(rays)
    pred=torch.empty((n,3),device=rays.device)
    for i in range(0,n,chunk):
        pred[i:i+chunk]=predict(tex,rays[i:i+chunk,:2])
    ref=rays[:,2:]
    totals=[]
    for i in range(0,n,chunk):
        part=slice(i,i+chunk)
        a,b=ref[part],pred[part]
        t,x,y=links[part].T
        delta=ref[t]-a
        change=pred[t]-b
        still=(t>=0)&(delta.abs().amax(1)<=5.)
        valid=t>=0
        residual=(change-delta).abs().mean(1)
        values=[(a-b).abs().sum(),valid.sum(),(residual*valid).sum(),still.sum(),
                (change.abs().mean(1)*still).sum(),((change.abs().amax(1)>20.)&still).sum()]
        edges=[]
        for j in (x,y):
            truth=ref[j]-a
            guess=pred[j]-b
            gradient=truth.abs().amax(1)
            strong=(j>=0)&(gradient>=30.)
            length=truth.square().sum(1).clamp(min=1.).sqrt()
            aligned=(truth*guess).sum(1)/length
            flat=(j>=0)&(gradient<=5.)
            edges.append(torch.stack([strong.sum(),(length*strong).sum(),(aligned*strong).sum(),
                        ((guess-truth).abs().mean(1)*strong).sum(),flat.sum(),(guess.abs().mean(1)*flat).sum()]))
        totals.append(torch.cat([torch.stack(values),edges[0]+edges[1]]))
    err,pairs,motion,same,dv,jumps,edges,contrast,dot,edge_error,flat,noise=torch.stack(totals).double().sum(0).tolist()
    if min(same,edges,contrast,flat)<=0:raise ValueError("Insufficient motion or edge evidence")
    return dict(observations=n,mae=err/(3*n),pairs=int(pairs),motion=motion/pairs,stationary=int(same),
                still=dv/same,jumps=jumps/same,strong=int(edges),contrast=dot/contrast,edge_mae=edge_error/edges,
                flat=int(flat),noise=noise/flat)


def blur(tex,sigma):
    # Normalized filtering prevents dark fringes from unused UV space.
    radius=round(3*sigma)
    x=torch.arange(-radius,radius+1,device=tex.device)
    g=torch.exp(-.5*(x/sigma).square())
    g=g/g.sum()
    coverage=(tex.amax(2)>1.).float()
    a=torch.cat([tex,coverage[:,:,None]],2).permute(2,0,1)[None]
    for h,w in ((1,len(g)),(len(g),1)):
        a=F.conv2d(a,g.reshape(1,1,h,w).expand(4,1,-1,-1).contiguous(),
                   groups=4,padding=(h//2,w//2))
    b=a[0].permute(1,2,0)
    return b[:,:,:3]/b[:,:,3:].clamp_min(.01)


def solve(image,rays,spacing=2.65):
    size=len(image)
    anchor=blur(gpu(image),1.25)
    training=rays if len(rays)<4800000 else rays[sample_indices(len(rays),4800000,rays.device)]
    field=recover(anchor,training,spacing,spacing,.042,.32,cyclic=False,iters=17,extent=size)
    mid=field-blur(field,3.8)
    return field,mid.clamp(-28.,28.)


def evidence(size,rays,links):
    # Vote for contrast only where the actual frames show it. This is in UV
    # space, so the resulting texture is independent of phase and camera.
    dev=rays.device
    sums=torch.zeros((size*size,2),device=dev)
    stride=max(1,len(rays)//5800000)
    for start in range(0,len(rays),stride*580000):
        part=slice(start,start+stride*580000,stride)
        s=rays[part]
        a=(s[:,:2]*(size-1)).round().long().clamp(0,size-1)
        ix=a[:,1]*size+a[:,0]
        for j in links[part,1:].T:
            w=(rays[j,2:]-s[:,2:]).abs().amax(1)
            strong=((w-9.)/33.).clamp(0.,1.)
            sums.index_add_(0,ix,torch.stack([torch.where(j>=0,strong,.55),torch.ones_like(w)],1))
    v=sums.reshape(size,size,2).permute(2,0,1)[None]
    edge,density=F.avg_pool2d(v,5,1,2,count_include_pad=False)[0]
    return (edge/density.clamp_min(.001)).unsqueeze(2),density.unsqueeze(2)


def variants(image,rays,links):
    field,mid=solve(image,rays)
    original=gpu(image)
    edge,density=evidence(len(image),rays,links)
    # Do not rewrite an unused patch or let a weak view wash out small islands.
    trust=(density*2.7).clamp(0.,1.)
    for label,sharp,mix in (("guided",.10+.68*edge,.075*edge),
                            ("detail",.19+.83*edge,.19*edge),("fine",.27+.79*edge,.26+.23*edge)):
        colour=original+(field+sharp*mid-original)*(trust*(1.-mix))
        yield label,colour.round().clamp(0,255)


def acceptable(a,b):
    # Edge contrast and gradient errors are compared only on strong source edges.
    return (b["contrast"]>=a["contrast"]*.974 and b["contrast"]<=a["contrast"]*1.155
            and b["edge_mae"]<=a["edge_mae"]+.68 and b["mae"]<=a["mae"]+1.55
            and b["jumps"]<=.86*a["jumps"] and b["still"]<=.92*a["still"]
            and b["noise"]<=.96*a["noise"] and b["motion"]<=a["motion"])