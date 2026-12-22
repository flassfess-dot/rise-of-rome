"""Fit colour changes over coherent patches of the priest's existing cloth atlas."""
import numpy as np
from scipy import ndimage as ndi

from refine_contours import gpu
import torch
from torch.nn import functional as F


def predict(tex,xy):
    sample=F.grid_sample(tex.permute(2,0,1)[None],(xy*2.-1.)[None,None],align_corners=True,mode="bilinear")
    return sample[0,:,0].T.contiguous()


def measure(tex,rays,links):
    # Adjacent views in time, same camera and pixel. Compare stationary
    # reference regions separately from regions of rapid source motion.
    xy=rays[:,:2]
    true=rays[:,2:]
    guess=predict(tex,xy)
    u,v=(xy*(len(tex)-1)).T
    body=(u<1024)
    robe=(u>1030)&(v>98)&(v<890)
    rows=links[:,1]
    near=rows.clamp_min(0)
    dt=true[near]-true
    dv=guess[near]-guess
    same=(dt.abs().amax(1)<=5.)&(rows>=0)
    out={}
    for name,pick in (("body",body),("robe",robe),("all",torch.ones_like(body))):
        good=pick&pick[near]&(rows>=0)
        still=good&same
        vec=(guess-true)[pick]
        if not still.any():raise ValueError("No matching samples from consecutive frames")
        out[name]=dict(observations=len(vec),pairs=int(good.sum()),stationary=int(still.sum()),
                       mae=float(vec.abs().mean()),rmse=float(vec.square().mean().sqrt()),
                       motion=float(dv[good].abs().mean()),motion_error=float((dt-dv)[good].abs().mean()),
                       still=float(dv[still].abs().mean()),
                       jumps=float((dv[still].abs().amax(1)>20).float().mean()))
    flat=tex[98:890,1041:2031]
    cur=flat[1:-1,1:-1]
    lap=cur-(flat[1:-1,:-2]+flat[1:-1,2:]+flat[:-2,1:-1]+flat[2:,1:-1])*.25
    out["roughness"]=float(lap.abs().mean())
    return out


def interpolate(theta,hh,ww,cyclic):
    if cyclic:theta=torch.cat((theta[:,-1:],theta,theta[:,:2]),1)
    h,w=theta.shape[:2]
    y=torch.arange(hh,dtype=theta.dtype,device=theta.device)*((h-1)/(hh-1))
    x=torch.arange(ww,dtype=y.dtype,device=y.device)
    x=1.+x*((w-3)/ww) if cyclic else x*((w-1)/(ww-1))
    coords=torch.stack(torch.meshgrid(y/(h-1),x/(w-1),indexing="ij")[::-1],2)
    return F.grid_sample(theta.permute(2,0,1)[None],(coords*2.-1.)[None],align_corners=True,
                         mode="bicubic",padding_mode="border")[0].permute(1,2,0)


@torch.no_grad()
def recover(tex,rays,sx,sy,prior,smooth,*,cyclic=True,iters=24,extent=1024):
    # Layout of the original priest_drape texture in the padded square.
    # Solve only a coarse residual, keeping the approved folds in the prior.
    L,T,W,H=(1040,20,992,884) if cyclic else (0,0,extent,extent)
    xy=rays[:,:2]
    u,v=(xy*(len(tex)-1)).T
    selected=(u>=L-.25)&(u<=(L+W-1)+1.25)&(v>=T-.25)&(v<=T+H-1+.25)
    pos=xy[selected]
    observed=rays[selected,2:]
    anchor=predict(tex,pos)
    residual=observed-anchor
    if cyclic:
        # Observations of the sash must not smear deep blue over linen.
        cc=anchor[:,2]-anchor[:,:2].mean(1)
        ref=observed[:,2]-observed[:,:2].mean(1)
        importance=.08+.92*(1.+((cc-ref)/34.).square()).reciprocal()
    else:
        importance=torch.ones_like(residual[:,0])
    h=round((H-1)/sy)+1
    w=round(W/sx) if cyclic else round((W-1)/sx)+1
    x=(u[selected]-L)*(w/W if cyclic else (w-1)/(W-1))
    y=(v[selected]-T)*((h-1)/(H-1))
    x=x.remainder(w) if cyclic else x.clamp(0,w-1)
    y=y.clamp(0,h-1)
    a=x.long().clamp_max(w-1 if cyclic else w-2)
    b=y.long().clamp_max(h-2)
    j=(a+1)%w
    ids=torch.stack((b*w+a,b*w+j,(b+1)*w+a,(b+1)*w+j),1)
    dx,dy=x-a,y-b
    wt=torch.stack(((1.-dx)*(1.-dy),dx*(1.-dy),(1.-dx)*dy,dx*dy),1)
    theta=torch.zeros((h*w,3),device=tex.device)
    den=torch.zeros_like(theta[:,:1])
    den.index_add_(0,ids.flatten(),wt.view(-1,1))
    bias=den.clamp(1.,sx*sy*4.)*prior+.09*sx*sy
    for i in range(iters):
        diff=residual-(theta[ids]*wt[:,:,None]).sum(1)
        huber=(1.+diff.square().mean(1)/(32 if i<4 else 15.)**2).rsqrt()
        weight=wt*(importance*huber)[:,None]
        delta=torch.zeros_like(theta)
        norm=torch.zeros_like(den)
        delta.index_add_(0,ids.flatten(),(weight[:,:,None]*diff[:,None]).reshape(-1,3))
        norm.index_add_(0,ids.flatten(),weight.reshape(-1,1))
        field=theta.view(h,w,3)
        p=field.roll(1,0)+field.roll(-1,0)+field.roll(1,1)+field.roll(-1,1)
        p[0]+=field[0]-field[-1]
        p[-1]+=field[-1]-field[0]
        if not cyclic:
            p[:,0]+=field[:,0]-field[:,-1]
            p[:,-1]+=field[:,-1]-field[:,0]
        gamma=smooth*den.clamp(min=.1*sx*sy,max=sx*sy*4)
        delta+=gamma*(p.reshape(-1,3)*.25-theta)-bias*theta
        theta+=.93*delta/(norm+bias+gamma)
    change=interpolate(theta.view(h,w,3),H,W,cyclic)
    out=tex.clone()
    out[T:T+H,L:L+W]+=change
    if cyclic:
        out[T:T+H,L-16:L]+=change[:,-16:]
        out[T:T+H,L+W:L+W+16]+=change[:,:16]
        out[:T,1024:]=out[T:T+1,1024:].clone()
        out[T+H:926,1024:]=out[T+H-1:T+H,1024:].clone()
    return out.clamp(0.,255.).round()


def seams(split,tri,uv):
    edges=np.vstack([tri[:,[i,(i+1)%3]] for i in range(3)])
    geom=split[edges]
    swap=geom[:,0]>geom[:,1]
    edges[swap]=edges[swap,::-1]
    ids=split[edges]
    order=np.lexsort((ids[:,1],ids[:,0]))
    pairs=edges[order].reshape(-1,2,2)
    if not np.array_equal(split[pairs[:,0]],split[pairs[:,1]]):raise ValueError("Check shell")
    coords=uv[pairs]*2047.
    return pairs[np.max(abs(coords[:,0]-coords[:,1]),axis=(1,2))>.1]


def regions(coords):
    u,v=coords.mean(2).transpose(2,0,1)
    return np.where(u<1024,0,np.where(v<920,1,np.where(u>1260,2,3)))


def transitions(split,tri,uv):
    pairs=seams(split,tri,uv)
    area=regions(uv[pairs]*2047)
    return pairs,area

def sample(colours,xy):
    return np.stack([ndi.map_coordinates(channel.astype(float),xy.T[::-1],order=1,mode="nearest")
                     for channel in colours.transpose(2,0,1)],axis=1)


def border(uv,pairs,area,chart):
    keep=(np.sort(area,axis=1)==[0,chart]).all(1)
    seg=pairs[keep].copy()
    rev=area[keep,0]!=0
    seg[rev]=seg[rev,::-1]
    uv0,uv1=(uv[seg]*2047.).transpose(1,0,2,3)
    # Use corresponding barycentric locations on both copies of each edge.
    step=(np.arange(32)+.5)/32
    def points(x):
        return (x[:,0,None]+step[None,:,None]*(x[:,1,None]-x[:,0,None])).reshape(-1,2)
    return points(uv0),points(uv1)


def join(tex,split,tri,uv):
    pairs,area=transitions(split,tri,uv)
    result=tex.copy()
    report={}
    for code,period,left,top,bottom,spread in [(1,992,1040,0,144,42.),(2,736,1296,936,1018,16.)]:
        a,b=border(uv,pairs,area,code)
        if not len(a) or np.ptp(b[:,1])>.01 or abs(np.ptp(b[:,0])-period)>2.:
            raise ValueError("Check chart seam")
        delta=sample(tex,a)-sample(tex,b)
        at=(b[:,0]-left)%period
        j=np.rint(at).astype(int)%period
        count=np.bincount(j,minlength=period)[:,None]
        sums=np.zeros((period,3))
        np.add.at(sums,j,delta)
        def smooth(x):return ndi.gaussian_filter1d(x,1.7,axis=0,mode="wrap")
        step=smooth(sums)/smooth(count).clip(.01)
        # Match fine variations at the seam. Let broader tones taper more gradually.
        yy=np.arange(top,bottom)[:,None,None]-np.mean(b[:,1])
        slow=ndi.gaussian_filter1d(step,4.7,axis=0,mode="wrap")
        move=slow*np.exp(-.5*(yy/spread)**2)+(step-slow)*np.exp(-.5*(yy/(spread*.44))**2)
        band=np.s_[top:bottom,left-16:left+period+16]
        result[band]=np.clip(tex[band]+np.pad(move,((0,0),(16,16),(0,0)),mode="wrap"),0,255).round()
        new=sample(result,a)-sample(result,b)
        report['waist' if code==1 else 'ankle']=[float(np.abs(x).mean()) for x in (delta,new)]
    return result,report


def weave(base,rays,split,tri,uv):
    if base.shape!=(2048,2048,3) or uv[:,1].max()>.50:
        raise ValueError("Expected the padded priest atlas")
    skin=recover(gpu(base),rays,2.7,2.7,.045,.30,cyclic=False)
    cloth=recover(skin,rays,3.2,5.4,.025,.5)
    return join(cloth.cpu().numpy().astype(np.uint8),split,tri,uv)


def quality(stats,seams):
    # Guard the outer panel separately. Whole-unit RGB alone favours noise.
    cloth=stats["robe"]
    if not (stats["roughness"]<1. and cloth["still"]<6. and cloth["jumps"]<.10):
        raise ValueError("Check high-frequency texture and temporal variation")
    if set(seams)!={"waist","ankle"} or any(not 0<=b<min(a,3.) for a,b in seams.values()):
        raise ValueError("Check waist or ankle colour transition")