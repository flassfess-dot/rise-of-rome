"""Fit one painted surface per part using shared projections from every camera and phase."""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from night_hull import render,native
from refine_source import ROOT
from refine_suite import verified
from rig_gltf import read_mesh

PARTS=("Deck","Body","Rail","Frame","Upright","Trim")


def setup(src):
    if not verified(src):raise ValueError("Check original export")
    with np.load(src/"standing.npz") as parts, np.load(src/"correction.npz") as pack:
        v=pack['base']
        scale=pack['scale']
        labels=parts["roles"]
    xyz,norm,faces,uv,tex=read_mesh(src/"walk.glb")
    diff,weld=cKDTree(v).query(xyz/scale)
    if diff.max()>.0004 or len(np.unique(weld))!=len(v):raise ValueError("Check atlas seams")
    kind=np.zeros(len(v),np.int32)
    for i,tag in enumerate(PARTS,1):kind[labels==tag]=i
    kind=kind[weld]
    if np.ptp(kind[faces],axis=1).any():raise ValueError("Mixed parts")
    return kind,faces,uv,tex


def observations(seq,k,track,parts):
    import torch
    from refine_contours import gpu
    xyz,faces,uv,tex,_=track
    kind,f,u,t=parts
    if not np.array_equal(faces,f) or not np.array_equal(uv,u) or not np.array_equal(t,tex):
        raise ValueError("Check UVs")
    moving=np.max(np.abs(xyz[:,kind!=0]-xyz[:1,kind!=0]))/seq.orbit.meters_per_pixel
    if moving>=.001:raise ValueError("Expected a fixed surface")
    size=len(tex)
    start=(int((uv[kind>0]*float(size-1)).min())//128)*128
    side=size-start
    o=seq.orbit
    pts=gpu(xyz/o.meters_per_pixel)
    all_faces=gpu(faces,torch.int32)
    fixed=gpu(faces[(kind[faces]!=0).all(1)],torch.int32)
    if not len(fixed):raise ValueError("No complete stationary triangle")
    local=gpu((uv*(size-1)-start)/(side-1))
    cam=gpu(np.stack([np.column_stack([o.basis(d,30),[*o.anchor,0]]) for d in range(32)]))
    n,s=xyz.shape[1],o.canvas_size
    pix=torch.empty((1,32,n,3),device='cuda')
    depth=torch.zeros((1,32,s,s),device='cuda',dtype=torch.int32)
    coords=torch.full((32,s,s,2),-1.,device='cuda')
    # The full depth buffer includes the figure, harness, wheels and animals in every pose.
    # Only complete tagged triangles are then projected, excluding the moving boundary.
    samples=[]
    for p in range(seq.period):
        depth.zero_()
        coords.fill_(-1.)
        k.call("project",n,32,1,pts[p],cam,pix,n)
        k.call("depth",len(all_faces),32,1,pix,all_faces,depth,n,len(all_faces),s)
        k.call("atlas_coords",len(fixed),32,1,pix,fixed,depth,local,coords,n,len(fixed),s)
        ref=gpu(np.stack([np.asarray(seq.frame(d,p)) for d in range(32)]))
        valid=(ref[:,:,:,3]>127)&(coords[:,:,:,0]>=0)
        # Within each view, rays at the same pixel into the static geometry are duplicates.
        idx=valid.flatten().nonzero().squeeze(1)
        vals=coords[valid]
        rgb=ref[valid][:,:3]
        samples.append((idx,vals,rgb))
    keys,cuv,col=(torch.cat(list(a)) for a in zip(*samples))
    distinct,mapping,counts=keys.unique(return_inverse=True,return_counts=True)
    first=torch.full_like(distinct,len(keys))
    first.scatter_reduce_(0,mapping,torch.arange(len(keys),device="cuda"),reduce="amin")
    locs=cuv[first]
    if ((locs[mapping]-cuv).abs().amax(1)*side>.15).float().mean()>.0001:
        raise ValueError("Inconsistent visibility")
    observations=torch.full((len(distinct),seq.period,3),torch.nan,device="cuda")
    for p,(i,v,c) in enumerate(samples):
        observations[torch.searchsorted(distinct,i),p]=c
    colors=observations.nanmedian(1).values
    if not torch.isfinite(colors).all():raise ValueError("Missing observations")
    direction=distinct//(s*s)
    rays=torch.cat([locs,colors,counts[:,None]/seq.period,direction[:,None]],dim=1)
    return rays.cpu().numpy(),start


def chart(kind,faces,uv,n,start):
    side=n-start
    ref=np.arange(256,dtype=np.uint8)
    lut=np.tile(ref[None,:,None],(256,1,3))
    coords=np.column_stack([uv*(n-1)-start,np.ones(len(uv))])
    values=np.ascontiguousarray(np.repeat(kind[:,None],2,axis=1)*30./255.,np.float32)
    raw=render(native(ROOT),coords,faces,values,lut,side)
    labels=np.rint(raw[:,:,0]/30.).astype(np.int32)
    all_faces=raw[:,:,3]>0
    use=labels!=0
    dist,ids=ndi.distance_transform_edt(~use,return_indices=True)
    # Pad the corrected islands without altering any of the neighbours.
    halo=(dist<2.8)&~all_faces&~ndi.maximum_filter(all_faces&~use,5)
    valid=labels.copy()
    valid[halo]=labels[tuple(ids[:,halo])]
    return valid


def predict(tile,rays):
    size=len(tile)
    pos=(rays[:,:2]*(size-1)).clip(0,size-1)
    lo=np.floor(pos).astype(int).clip(0,size-2)
    x,y=(pos-lo).T
    i=lo[:,1]*size+lo[:,0]
    idx=np.stack([i,i+1,i+size,i+size+1],axis=1)
    weights=np.stack([(1-x)*(1-y),x*(1-y),(1-x)*y,x*y],axis=1)
    return (tile.reshape(-1,3)[idx]*weights[:,:,None]).sum(1)


def spread(codes,delta,sigma):
    result=np.zeros_like(delta)
    for k in np.unique(codes):
        if not k:continue
        region=codes==k
        support=ndi.gaussian_filter(region.astype(np.float32),sigma)
        t=ndi.gaussian_filter(delta*region[:,:,None],(sigma,sigma,0.))
        result[region]=t[region]/np.maximum(.001,support[region,None])
    return result


def deck_weights(rays,codes):
    # The open end of a deck occupies many more pixels than an oblique view.
    # Limit its leverage on the darker corners that are only visible side-on.
    pos=np.rint(rays[:,:2]*(len(codes)-1)).astype(int)
    deck=codes[pos[:,1],pos[:,0]]==1
    direction=rays[:,6].astype(int)
    counts=np.bincount(direction[deck],weights=rays[deck,5],minlength=32)
    weights=np.ones(len(rays))
    if deck.any():
        w=counts.max()/np.maximum(counts,1.)
        weights[deck]=np.clip(w[direction[deck]]**.92,1.,3.2)
    return weights


def estimate(tile,rays,codes,*,detail=False):
    from refine_color import refine
    pred=predict(tile,rays)
    r,g,b=pred.T
    want=rays[:,2:5]
    R,G,B=want.T
    blue=(b>1.3*r+6.)&(b>1.22*g)
    indigo=(B>1.3*R+6.)&(B>1.22*G)
    warm=(r>1.2*b+4.)
    copper=(R>1.2*B+4.)
    # Prevent saturated blue from the sides spilling onto wood and shadowed fittings.
    wrong=((blue!=indigo)&(want.max(1)>42.))|(warm&~copper&(want.mean(1)>110.))
    weights=rays[:,5]*np.where(wrong,.19 if detail else .09,1.)*deck_weights(rays,codes)
    full=np.column_stack([rays[:,:5],weights])
    from refine_contours import gpu
    if detail:return refine(tile.copy(),gpu(full),passes=50,diffusion=.15,anchor=.021,robust_floor=2.7)
    obs=refine(tile.copy(),gpu(full),passes=40,diffusion=.24,anchor=.052,robust_floor=3.5)
    return obs


def apply_balanced(tile,obs,codes,sigma=.75,mix=.62):
    # Project the correction onto a bounded range of material colours in the current atlas.
    raw=tile.astype(np.float32)
    diff=obs.astype(np.float32)-raw
    change=spread(codes,diff,sigma)*mix+diff*(1.-mix)
    a=raw.mean(2)
    shade=change.mean(2).clip(-70.,68.)
    direction=np.clip(raw/np.maximum(a[:,:,None],11.),.21,2.52)
    colour=change-shade[:,:,None]*direction
    width=np.where(codes==2,16.,11.)
    change=shade[:,:,None]*direction+.63*np.clip(colour,-width[:,:,None],width[:,:,None])
    result=np.rint(raw+change).clip(0,255).astype(np.uint8)
    result[codes==0]=tile[codes==0]
    return result


def type_ids(rgb):
    r,g,b=rgb.T
    return (b>1.3*r+6.)&(b>1.22*g)


def levels(base,blended,rays,codes):
    # A finite set of robust percentiles transfers the brightness range within a material.
    # Do not let a few nearly white pinpoints drive the entire shaded surface to white.
    raw=predict(base,rays)
    trial=predict(blended,rays)
    seen=rays[:,2:5]
    q=np.array([.01,.07,.22,.40,.6,.77,.88,.94,.98,.995])
    pos=np.rint(rays[:,:2]*(len(base)-1)).astype(int)
    surface=codes[pos[:,1],pos[:,0]]
    current=blended.astype(np.float32)
    real_blue=type_ids(seen)
    base_blue=type_ids(raw)
    result=current.copy()
    inside=codes>0
    azure=np.zeros_like(inside)
    azure[inside]=type_ids(base[inside].astype(float))
    for role in np.unique(surface):
        if not role:continue
        for blue in [False,True]:
            select=(surface==role)&(base_blue==blue)&(real_blue==blue)&(rays[:,5]>.2)
            if select.sum()<390:continue
            u,v=np.quantile(trial[select].mean(1),q),np.quantile(seen[select].mean(1),q)
            use=(codes==role)&(azure==blue)
            rgb=current[use]
            tone=rgb.mean(1)
            offset=np.interp(tone,u,v-u)
            strength=.59 if blue else (.26 if role==1 else .48)
            gain=(strength*offset/np.maximum(tone,15.)).clip(-.52,.60)
            result[use]=rgb*(1.+gain[:,None])
    return np.rint(result.clip(0,255)).astype(np.uint8)



def preserve_shading(tile,obs,codes,rays):
    """Retain local contrast while limiting the chromatic residual within each material."""
    base=apply_balanced(tile,obs,codes,.70,.25)
    correction=obs.astype(float)-base
    shade=correction.mean(-1,keepdims=True)
    value=base+.36*shade+.216*(correction-shade).clip(-18.,18.)
    value[codes==0]=tile[codes==0]
    value=np.rint(value.clip(0,255)).astype(np.uint8)
    mapped=levels(tile,value,rays,codes)
    return np.rint(value*.52+mapped*.48).astype(np.uint8)


def reflectance_pass(base,rays,codes):
    """Use a second robust pass with a modest weight on visible warm rail highlights."""
    from refine_contours import gpu
    from refine_color import refine
    pos=np.rint(rays[:,:2]*(len(codes)-1)).astype(int)
    role=codes[pos[:,1],pos[:,0]]
    rgb=rays[:,2:5]
    start=predict(base,rays)
    mag=(start-rgb).mean(1)
    severe=(np.abs((start-rgb)-mag[:,None]).max(1)>53.)
    shine=np.clip((rgb.mean(1)-103.)/53.,0.,1.)*(rgb[:,0]>rgb[:,2]+28.)*(role==3)
    weights=rays[:,5]*np.where(severe,.52,1.)*(1.+.7*shine)
    return refine(base.copy(),gpu(np.column_stack([rays[:,:5],weights])),passes=38,diffusion=.08,anchor=.045,robust_floor=2.2)


def blend_finish(base,opt,codes):
    """Constrain lightness and chroma separately, leaving the deck and adjacent charts intact."""
    if (np.any(codes<0) or np.any(codes>len(PARTS))
            or codes.shape!=base.shape[:2] or base.shape!=opt.shape):
        raise ValueError("Check stationary surface labels")
    b=base.astype(float)
    residual=opt-b
    tone=residual.mean(2)
    rgb=residual-tone[:,:,None]
    allowed=codes>1
    positive=np.where(codes==3,70.,48.)
    max_tint=np.where(codes==2,25.,15.)
    delta=tone.clip(-49.,positive)[:,:,None]+np.clip(rgb,-max_tint[:,:,None],max_tint[:,:,None])
    result=b+delta*.82
    result[~allowed]=b[~allowed]
    return np.rint(result.clip(0.,255.)).astype(np.uint8)