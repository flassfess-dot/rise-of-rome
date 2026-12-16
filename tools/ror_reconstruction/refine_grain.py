"""Restore a wooden loading platform and regularise the painted shell in separate charts."""
import numpy as np
from scipy import ndimage as ndi

from refine_cart_palette import PARTS,predict
from refine_woodwork import CARTS


def edges(codes):
    """Keep neighbouring texels connected only within one material label."""
    mask=np.flatnonzero(codes.ravel()>0)
    idx=np.full(codes.size,len(mask),int)
    idx[mask]=np.arange(len(mask))
    idx=idx.reshape(codes.shape)
    pairs=[]
    for i,j in [(0,1),(1,0)]:
        start=codes[:-i or None,:-j or None]
        ys,xs=np.where((start>0)&(start==codes[i:,j:]))
        pairs.append(np.column_stack([idx[ys,xs],idx[ys+i,xs+j]]))
    return idx,np.vstack(pairs)


def regularise(base,r,codes,lam,reg,grain):
    """Use robust data and edge residuals, keeping the three colour channels together on edges."""
    import torch
    from refine_contours import gpu
    if (base.shape!=(*codes.shape,3) or codes.shape[0]!=codes.shape[1] or
            codes.min()<0 or codes.max()>len(PARTS) or not np.any(codes)):
        raise ValueError("Check stationary surface labels")
    size=len(base)
    idx,pairs=edges(codes)
    u,v=gpu(pairs,torch.long).T
    pos=np.clip(r[:,:2]*(size-1.),0.,size-1.)
    lo=pos.astype(int).clip(0,size-2)
    a,b=lo.T
    x,y=(pos-lo).T
    w=gpu(np.stack([(1-x)*(1-y),x*(1-y),(1-x)*y,x*y],1))
    ids=gpu(np.stack([idx[b,a],idx[b,a+1],idx[b+1,a],idx[b+1,a+1]],1),torch.long)
    rgb=gpu(base[codes>0])
    raw=torch.cat([rgb,torch.zeros_like(rgb[:1])])
    cur=raw.clone()
    c0=predict(base,r)
    # Lock samples falling outside any of the editable charts at their actual colour.
    obs=gpu(r[:,2:5]-c0)+(raw[ids]*w[:,:,None]).sum(1)
    q=np.rint(pos).astype(int)
    role=codes[q[:,1],q[:,0]]
    rail=role==3
    warm=(r[:,2]>r[:,4]+28.)&(rail)
    gain=np.clip((r[:,2:5].mean(1)-103.)/53.,0.,1.)*warm
    diff=r[:,2:5]-c0
    wrong=np.max(np.abs(diff-diff.mean(1,keepdims=True)),1)>53.
    weight=gpu(r[:,5]*np.where(wrong,.52,1.)*(1.+.78*gain))[:,None]
    count=torch.zeros_like(cur)
    grad=torch.zeros_like(cur)
    region=gpu(codes[codes>0],torch.long)
    strength=gpu(np.array([0.,grain,lam,lam,lam*1.15,lam,lam]))[region[u],None]
    protect=(1.+((raw[u]-raw[v])**2).mean(1,keepdims=True)/70.**2).rsqrt()
    for it in range(45):
        count.zero_()
        grad.zero_()
        err=obs-(cur[ids]*w[:,:,None]).sum(1)
        scale=2.2+6.*max(0.,1.-it/32.)**2
        robust=(scale**2+err**2).rsqrt()*weight
        contrib=robust[:,None,:]*w[:,:,None]
        count.index_add_(0,ids.flatten(),contrib.reshape(-1,3))
        grad.index_add_(0,ids.flatten(),(contrib*err[:,None,:]).reshape(-1,3))
        edge=cur[v]-cur[u]
        blend=strength*protect*(19.**2+(edge**2).mean(1,keepdims=True)).rsqrt()
        value=edge*blend
        for sign,i in ((1.,u),(-1.,v)):
            count.index_add_(0,i,(blend*1.65).expand(-1,3))
            grad.index_add_(0,i,value*sign)
        cur.add_(.96*(grad+reg*(raw-cur))/(count+reg)).clamp_(0,255)
        cur[-1]=0.
    out=base.copy()
    out[codes>0]=cur[:-1].round().byte().cpu().numpy()
    return out


def bounded(base,corrected,codes,lim):
    delta=corrected.astype(float)-base
    shift=delta.mean(-1,keepdims=True)
    band=np.where(codes==2,lim*.63,lim*.33)[:,:,None]
    shade=np.maximum(-lim,np.minimum(shift,np.where(codes==3,1.30*lim,lim)[:,:,None]))
    delta=shade+np.clip(delta-shift,-band,band)
    delta[codes<=1]=0.
    return np.rint(np.clip(base+delta,0.,255.)).astype(np.uint8)


def inverse(uv,f,xyz,c,pts):
    faces=f[(abs(xyz[f,2]-c.z)<.002).all(1)]
    if len(faces)!=71:raise ValueError("Expected the fan of a flat, bevelled platform")
    samples=np.full((len(pts),2),np.nan)
    for tri in faces:
        a,b,d=uv[tri]
        sel=np.where(((uv[tri].min(0)-.001<=pts)&(pts<=uv[tri].max(0)+.001)).all(1))[0]
        if not len(sel):continue
        basis=np.array([b-a,d-a])
        if abs(np.linalg.det(basis))<1.e-6:raise ValueError("Collapsed top triangle")
        coeff=(pts[sel]-a)@np.linalg.inv(basis)
        mat=np.column_stack([1.-coeff.sum(1),coeff])
        valid=mat.min(1)>-1.e-5
        samples[sel[valid]]=mat[valid]@xyz[tri,:2]
    return samples


def upper_face(seq,track,kind,start):
    """Use exported positions at the UV seams, including the shortened rear edge."""
    frames,faces,uv,tex,_=track
    deck=kind==1
    tri=faces[deck[faces[:,0]]]
    if not deck[tri].all():raise ValueError("Floor shares a face with another object")
    local=np.searchsorted(np.flatnonzero(deck),tri)
    return uv[deck]*(len(tex)-1)-start,local,frames[0,deck]/seq.orbit.meters_per_pixel


def sample_top(name,geometry,rays,codes):
    c=CARTS[name]
    q=rays[:,:2]*(len(codes)-1)
    x,y=np.rint(q).astype(int).T
    ids=np.flatnonzero(codes[y,x]==1)
    observed=inverse(*geometry,c,q[ids])
    valid=np.isfinite(observed[:,0])
    rows,cols=np.where(codes==1)
    xy=inverse(*geometry,c,np.column_stack([cols,rows]))
    top=np.isfinite(xy[:,0])
    if valid.sum()<100 or top.sum()<100:raise ValueError("Missing deck evidence")
    return rays[ids[valid]],observed[valid],(rows[top],cols[top]),xy[top]


def deck_tile(current,t,points,indices,xy,name,detail=1.12,keep=.39):
    """Combine measured colour with a plank pattern in the registered floor plane."""
    z=t[:,2:5].astype(float)
    r,g,h=z.T
    count=t[:,5]
    view=t[:,6].astype(int)
    valid=(r>=h*1.12)&(g>=h*.98)&(r>g*.96)&(r<234.)&(r>5.)
    weights=np.where(valid,1.,.017)*count
    # In registered ground-plane coordinates rather than UV space.
    def coords(xy):
        loc=(xy[:,::-1]+[0.,64.])*2
        if not (np.all(loc>=0.) and np.all(loc<[249.,257.])):
            raise ValueError("Unexpected deck extent")
        return loc
    sample=coords(points)
    x=xy[:,0]
    dst=coords(xy)
    def splat(pos,rgb,w):
        data=np.zeros((250,258,4))
        lower=pos.astype(int)
        f=pos-lower
        for i,j in [(0,0),(0,1),(1,0),(1,1)]:
            alpha=w*(1.-np.abs(f-[i,j])).prod(1)
            np.add.at(data,tuple((lower+[i,j]).T),np.column_stack([rgb*alpha[:,None],alpha]))
        return data
    def blurred(data,sigma):
        v=ndi.gaussian_filter(data,(sigma*2,sigma*2,0.))
        return v[:,:,:3]/np.maximum(.00001,v[:,:,3:]),v[:,:,3]
    def pick(data,pos=dst):
        return np.stack([ndi.map_coordinates(v,pos.T,order=1) for v in np.moveaxis(data,-1,0)],axis=-1)
    data=splat(sample,z,weights)
    init,_=blurred(data,1.9)
    err=(z-pick(init,sample)).mean(1)
    confidence=weights/np.sqrt(1.+(err/22.)**2)
    raw=splat(sample,z,confidence)
    inside=pick(blurred(raw,10.)[0])
    body,support=blurred(raw,1.23)
    tone=pick(body)
    surface=pick(support[:,:,None])
    broad=pick(blurred(raw,4.2)[0])
    # Suppress the imprint in the occluded region, keeping a soft contact shadow.
    f=np.clip((surface-.04)/.28,0.,1.)
    floor=tone*f+broad*(1.-f)
    floor=np.maximum(floor,.84*inside)
    mid=pick(blurred(raw,.62)[0])
    # The rear opening exposes the widest uninterrupted area of wood.
    center=confidence*np.exp(-.5*((view-24)/1.44)**2)
    relief=splat(sample,z,center)
    rear,w=blurred(relief,.52)
    soft,_=blurred(relief,1.78)
    high=pick(rear-soft).mean(1)*np.clip(pick(w[:,:,None])[:,0]/.11,0.,1.)
    # The high-sided carts show four strong divisions at the open end.
    # These are texture features. No slots or new geometry are introduced.
    if name=="chariot_archer":
        joints=-.08*np.exp(-.5*(((x+2.7)%9.1-4.55)/.50)**2)
    else:
        span=18.9 if name=="chariot" else 24.9
        offset=.1 if name=="chariot" else .45
        dist=(x-offset+span)%span-span*.5
        joints=-.49*np.exp(-.5*(dist/.73)**2)+.087*np.exp(-.5*((dist-1.42)/.73)**2)
    tint=np.clip((mid-tone).mean(1),-13.,13.)*f[:,0]
    change=.46*tint+1.05*np.clip(high,-20.,20.)
    wood=floor*(1.+joints[:,None]*detail)+(detail*change)[:,None]*np.array([1.18,.97,.72])
    u,v=indices
    old=current[u,v]
    supported=keep*f*np.clip((tone.mean(1,keepdims=True)/np.maximum(inside.mean(1,keepdims=True),2.)-.35)*1.8,0.,1.)
    value=wood+(old-wood)*supported
    value[:,0]=np.maximum(value[:,0],value[:,2]*1.3)
    result=current.copy()
    result[u,v]=np.rint(value.clip(0.,255.)).astype(np.uint8)
    return result


def finish(base,rays,codes,name,geometry):
    """Treat the deck, the fittings and the painted body as separate surfaces."""
    if name=="chariot_archer":
        observed=regularise(base,rays,codes,.11,.005,.48)
    else:
        observed=regularise(base,rays,codes,.06,.015,.25)
    current=bounded(base,observed,codes,72.)
    current[codes==1]=observed[codes==1]
    t,points,indices,xy=sample_top(name,geometry,rays,codes)
    result=deck_tile(current,t,points,indices,xy,name)
    if not np.array_equal(result[codes==0],base[codes==0]):raise ValueError("Leaked outside material charts")
    def roughness(im):
        # Mean absolute difference between adjacent floor samples on the upper surface.
        region=np.zeros(codes.shape,bool)
        region[indices]=True
        values=[]
        light=im.mean(2)
        for i,j in [(0,1),(1,0)]:
            use=region[:-i or None,:-j or None]&region[i:,j:]
            values.append(np.abs(light[:-i or None,:-j or None]-light[i:,j:])[use])
        return float(np.mean(np.concatenate(values)))
    stats=dict(top_texels=len(xy),deck_samples=len(t),mean_edge_before=roughness(base),mean_edge_after=roughness(result))
    if not stats['mean_edge_after']<stats['mean_edge_before']:raise ValueError("Check floor noise")
    return result,stats