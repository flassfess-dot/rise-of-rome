"""Preserve broad tones, use a denser fit on woven areas, and audit temporal colour."""
import numpy as np
from scipy import ndimage as ndi
import torch

from refine_color import projected_samples,refine
from refine_contours import gpu
from refine_robe_linen import recover,predict
from refine_silhouette_export import colour_mask
from rig_gltf import read_mesh


def rays_for(seq,xyz,faces,uv,tex):
    rays,_,links=projected_samples(seq,30,xyz,faces,uv,tex,seq.period,
                                   seq.period*32*seq.orbit.canvas_size**2,temporal=True)
    return rays,links


def stats(tex,rays,links,basket):
    xy=rays[:,:2]
    true=rays[:,2:]
    guess=predict(gpu(tex),xy)
    u,v=(xy*(len(tex)-1)).round().long().T
    cargo=u>1027
    rigid=gpu(basket,torch.bool)[v.clamp_max(1023),u.clamp_max(1023)]&~cargo
    rows=links[:,1]
    near=rows.clamp_min(0)
    dt=true[near]-true
    dv=guess[near]-guess
    same=dt.abs().amax(1)<=5.
    out={}
    for name,pick in (("body",~(rigid|cargo)),("basket",rigid),("fruit",cargo),("all",u>=0)):
        good=pick&pick[near]&(rows>=0)
        still=good&same
        if not pick.any():continue
        vec=(guess-true)[pick]
        if not still.any():raise ValueError("Check temporal observations")
        out[name]=dict(observations=len(vec),pairs=int(good.sum()),stationary=int(still.sum()),
                       mae=float(vec.abs().mean()),motion_error=float((dt-dv)[good].abs().mean()),
                       still=float(dv[still].abs().mean()),
                       jumps=float((dv[still].abs().amax(1)>20).float().mean()))
    return out


def basecoat(src,reference,side):
    a=read_mesh(reference/"unpainted.glb")
    b=read_mesh(src/"walk.glb")
    if any(not np.array_equal(a[i],b[i]) for i in [2,3]):raise ValueError("Check initial atlas")
    raw=a[-1].astype(float)
    # Normalize at unpainted margins so that the black background never darkens a UV island.
    weight=(raw.max(2)>1).astype(float)
    prior=ndi.gaussian_filter(raw,(1.25,1.25,0))
    prior/=ndi.gaussian_filter(weight,1.25).clip(.01)[:,:,None]
    return np.pad(prior,((0,side-1024),(0,side-1024),(0,0)),mode="edge")


def cargo_colour(tex,rays):
    if len(tex)==1024:return []
    selected=rays[:,0]*(len(tex)-1)>1027.
    xy=rays[selected,:2]*(len(tex)-1)
    rgb=rays[selected,2:]
    counts=[]
    for i in range(4):
        top=128*i
        inside=(xy[:,1]>=top)&(xy[:,1]<top+128)
        if int(inside.sum())<100:raise ValueError("No views of fruit")
        counts.append(int(inside.sum()))
        uv=(xy[inside]-gpu(np.array([1024.,top])))/127.
        rays_i=torch.cat([uv,rgb[inside]],1)
        radius=np.linspace(0,127,24)-64.
        depth=np.hypot(radius[:,None],radius[None,:])/53.
        prior=np.array([58.,27.,11.])+np.exp(-.5*(depth/.35)**2)[:,:,None]*[52.,26.,12.]
        colour=refine(prior,rays_i,passes=15,diffusion=.32,anchor=.4,robust_floor=14.)
        idx=np.indices((128,128))*(23./127.)
        patch=np.stack([ndi.map_coordinates(x.astype(float),idx,order=3,mode="nearest") for x in colour.transpose(2,0,1)],2)
        tex[top:top+128,1024:]=patch.clip(0,255).round().astype(np.uint8)
    return counts


def paint(prior,basket,rays,coarse=2.7,fine=2.1):
    raw=gpu(prior)
    cover=raw.clone()
    broad=recover(raw,rays,coarse,coarse,.047,.31,cyclic=False,iters=20)
    uv=rays[:,:2]
    a,b=(uv*(len(prior)-1)).round().long().T
    mask=gpu(basket,torch.bool)
    pick=(a<1024)&mask[b.clamp_max(1023),a.clamp_max(1023)]
    close=recover(raw,rays[pick],fine,fine,.025,.21,cyclic=False,iters=20)
    cover[:1024,:1024]=torch.where(mask[:,:,None],close[:1024,:1024],broad[:1024,:1024])
    result=cover.round().clamp(0,255).byte().cpu().numpy()
    counts=cargo_colour(result,rays)
    return result,counts