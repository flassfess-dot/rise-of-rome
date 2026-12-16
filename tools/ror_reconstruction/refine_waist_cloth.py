"""A single, smooth garment atlas. Preserve the sash and reject the blue interior below it."""
import argparse
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import torch

from night_worker import save,sha
from refine_action_bundle import checked
from refine_cart_palette import predict
from refine_cart_publish import install
from refine_cart_views import light,gpu
from refine_color import refine
from refine_driver_paint import basecolour,groups
from refine_silhouette_export import colour_mask,validate_export
from refine_source import output_folder
from refine_stance import ease
from refine_waist_sources import UNITS
from rig_gltf import read_mesh

SASH={"chariot_archer":127.,"chariot":123.,"scythed_chariot":132.}


def stencil(params,name):
    x,y,z=params[:,:3].T
    # Sashes are visible high on the plain unit and the archer. On the team
    # the blue starts at the top, above this patch. Preserve its leather belt.
    h=z-SASH[name]
    return np.where(h>=0.,4,groups(params,name)[0])


def observations(src,pos,mask,name):
    rays=np.load(src/"walk.npy")
    aux=[np.load(src/(act+".npy")) for act in ("idle","attack","death")]
    obs=np.vstack([rays,*aux])
    index=np.zeros(mask.shape,int)
    index[mask]=np.arange(mask.sum())
    points=np.rint(obs[:,:2]*(len(mask)-1)).astype(int)
    i,j=points.T
    nearest=ndi.distance_transform_edt(~mask,return_indices=True)[1]
    ids=index[tuple(nearest[:,j,i])]
    location=pos[ids,2]
    r,g,b=obs[:,2:5].T
    blue=(b>r+12.)&(b>g+9.)
    okay=(blue==(location>=SASH[name]))|(abs(location-SASH[name])<1.6)
    weight=np.where(np.arange(len(obs))<len(rays),1.,1.65)
    weighted=np.ascontiguousarray(np.column_stack([obs[okay,:5],weight[okay]]),np.float32)
    return rays,weighted,ids,okay,nearest


def denoise(before,fit,pos,index,ok,name):
    materials=stencil(pos,name)
    prior=basecolour(pos,name,before)
    prior[materials==4]=[18.,21.,154.]
    # Samples on distinct UV islands can be neighbours on the actual surface.
    space=np.column_stack([pos[:,:3]*[1.,1.,1.25],pos[:,3:6]*1.6,materials*50.])
    dist,nb=cKDTree(space).query(space,k=40)
    trust=np.bincount(index[ok],minlength=len(pos)).astype(float)
    obs=fit.astype(float)
    blue=obs[:,2]>obs[:,0]+9.
    good=blue==(materials==4)
    conf=(.08+.92*ease((trust-.25)/17.))*np.where(good,1.,.04)
    kernel=np.exp(-.5*(dist/1.53)**2)
    raw=kernel*conf[nb]
    def average(data,w):
        return np.einsum("nk,nkc->nc",w,data[nb])/w.sum(1,keepdims=True).clip(.0001)
    mean=average(obs,raw)
    for _ in range(2):
        dev=np.linalg.norm(obs[nb]-mean[:,None],axis=-1)
        mean=average(obs,raw/np.sqrt(1.+(dev/36.)**2))
    # Preserve a narrow dark edge and boot straps, suppress uncorrelated
    # light and dark specks produced by opposing directions of illumination.
    light=mean.mean(1)
    detail=np.clip(obs.mean(1)-light,-30.,30.)*conf*.28
    value=(light+detail).clip(9.,234.)
    hue=np.array([[1.,1.,1.],[1.41,.97,.62],[1.32,.964,.716],[1.135,.986,.879],[.29,.34,2.37]])
    tone=hue[materials]
    result=value[:,None]*tone+np.clip(mean-light[:,None]*tone,-12.,12.)*.68
    result[materials==4]=mean[materials==4]
    strength=ease((raw.sum(1)-.37)/3.3)[:,None]
    target=prior+(result-prior)*strength
    return target.clip(0.,255.),materials


def report(tile,after,mask,pos,walk,idx,name):
    role=stencil(pos,name)[idx[:len(walk)]]
    err=[]
    for im in (tile,after):
        chunks=[np.abs(predict(im,part)-part[:,2:5]).mean(1) for part in np.array_split(walk,12)]
        err.append(np.concatenate(chunks))
    error=np.stack(err,1)
    stats={}
    for i,group in enumerate(("all","foot","leg","cloth","sash")):
        sel=role==i if i else np.ones(len(walk),bool)
        if np.any(sel):stats[group]=error[sel].mean(0).tolist()
    valid=pos[:,2]<SASH[name]-3.
    a,b=[im[mask].astype(float) for im in (tile,after)]
    stats["blue"]=[int(((q[:,2]>q[:,0]+18.)&valid).sum()) for q in (a,b)]
    d,nn=cKDTree(pos[:,:3]).query(pos[:,:3],k=7)
    stats["grain"]=[float(np.mean(abs(q-q[nn[:,1:]].mean(1))[valid])) for q in (a,b)]
    return stats


def paint(fit,source,dest):
    checked(fit,"fit.json")
    proof=checked(source,"rays.json")
    if proof["fit"]!=sha(fit/"fit.json"):raise ValueError("Check geometry")
    name=fit.name
    _,_,faces,u,tex=read_mesh(fit/"walk.glb")
    with np.load(source/"uv.npz") as data:
        mask,pos,start,chosen=data["valid"],data["pos"],int(data["start"]),data["chosen"]
    allow=colour_mask(len(tex),u,faces,chosen)
    tile=tex[start:,start:]
    walk,obs,idx,ok,nearest=observations(source,pos,mask,name)
    before=tile[mask].astype(float)
    raw=refine(tile,gpu(obs),passes=27,diffusion=.16,anchor=.13,robust_floor=7.)
    result,_=denoise(before,raw[mask],pos,idx,ok,name)
    after=tex.copy()
    local=after[start:,start:]
    local[mask]=np.rint(result).astype(np.uint8)
    dist=ndi.distance_transform_edt(~mask)
    halo=(dist<2.6)&~mask&allow[start:,start:]
    local[halo]=local[tuple(nearest[:,halo])]
    after[~allow]=tex[~allow]
    # Separate evidence for sandals, calves, tunic and the blue sash.
    # Work near the soft fit to recover the observed hem and directional folds.
    detail=refine(local,gpu(np.ascontiguousarray(walk[:,:5])),passes=30,diffusion=.30,anchor=1.5,robust_floor=4.)
    codes=stencil(pos,name)
    zone=np.zeros(mask.shape,int)
    zone[mask]=np.arange(mask.sum())
    area=allow[start:,start:]&(dist<2.6)
    point=zone[tuple(nearest[:,area])]
    kind=codes[point]
    body=pos[point,2]
    base=tile[area].astype(float)
    smooth=local[area].astype(float)
    sharp=detail[area].astype(float)
    # No plank colours on a calf. Keep the high-frequency leather straps.
    leg=kind==2
    fabric=kind==3
    scale=np.where(fabric,.44,.74)
    delta=sharp-smooth
    lum=delta.mean(1)
    tint=delta-lum[:,None]
    target=smooth+scale[:,None]*(lum.clip(-41.,42.)[:,None]+tint.clip(-10.,10.))
    target[leg]=smooth[leg]+.93*delta[leg]
    limit=SASH[name]
    if name!="scythed_chariot":
        fade=ease((body-limit+1.5)/2.5)[:,None]
        target+=fade*(base-target)
    else:
        fade=ease((body-124.)/3.5)[:,None]
        target+=fade*(base-target)
    # The boot soles and their edges already agree well with the floor.
    shoe=ease((body-(71. if name=="chariot_archer" else 68.))/3.5)
    target=base+shoe[:,None]*(target-base)
    local[area]=np.rint(target.clip(0.,255.)).astype(np.uint8)
    stats=report(tile,local,mask,pos,walk,idx,name)
    dest.mkdir(exist_ok=False,parents=True)
    file=dest/"walk.glb"
    install(fit/"walk.glb",file,tex,after,allow)
    validate_export(dest,"walk")
    print(name,stats,flush=True)
    save(dest/"paint.json",dict(stats=stats,fit=sha(fit/"fit.json"),rays=sha(source/"rays.json"),
         changed=int(np.any(tex!=after,axis=2).sum()),files={p.name:sha(p) for p in dest.iterdir() if p.is_file()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("fit","rays","output"):parser.add_argument(arg)
    parser.add_argument("names",nargs="+",choices=UNITS)
    args=parser.parse_args()
    light()
    for name in args.names:
        paint(*(output_folder(path,name) for path in (args.fit,args.rays,args.output)))
        torch.cuda.empty_cache()