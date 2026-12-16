"""Identify the inside of the box in 3D before assigning paint from occupied views."""
import numpy as np
from scipy import ndimage as ndi

from refine_phase_colour import balance
from refine_silhouette_export import colour_mask


def inside(xyz,tri,uv,body,size):
    q=xyz[tri]
    normal=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0])
    radial=q.mean(1)-[0.,60.,90.]
    radial[:,2]=0.
    inward=(normal*radial).sum(1)<-6.*np.linalg.norm(normal,axis=1)
    sub=tri[body[tri].all(1)&inward]
    t=uv[sub]*(size-1)
    lo=np.floor(t.min(1)).astype(int).clip(0,size-2)
    hi=(np.floor(t.max(1)).astype(int)+2).clip(2,size)
    a,b=lo.T
    c,d=hi.T
    counts=np.zeros((size+1,size+1),np.int32)
    for y,x,change in ((b,a,1),(d,c,1),(d,a,-1),(b,c,-1)):
        np.add.at(counts,(y,x),change)
    mask=counts.cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32)[:-1,:-1]>0
    return ndi.maximum_filter(mask,3)&colour_mask(size,uv,tri,body)


def lining(base,fitted):
    # The unoccupied lining is known. Allow shaded paint and trim in assembled
    # views, but never let a bright shirt or skin replace a dark blue panel.
    r,g,b=base.T.astype(float)
    blue=(b>1.3*r+3)&(b>1.22*g+2)
    ref=base.astype(float)
    change=fitted-ref
    c=np.clip(change,-34,34)
    c[blue,:2]=np.clip(change[blue,:2],-24,20)
    c[blue,2]=np.clip(change[blue,2],-92,144)
    value=ref+c
    value[blue,0]=np.minimum(value[blue,0],value[blue,2]*.58+2.)
    value[blue,1]=np.minimum(value[blue,1],value[blue,2]*.68+2.)
    return np.clip(np.rint(value),0,255).astype(np.uint8)


def apply_shift(image,new,mask,light,chroma):
    delta=new[mask].astype(float)-image[mask]
    y=delta.mean(1,keepdims=True)
    shift=np.clip(y,-light,light)+np.clip(delta-y,-chroma,chroma)
    return np.clip(np.rint(image[mask]+shift),0,255).astype(np.uint8)


def restore(k,rays,links,plate,image,allow,ids,tri,uv,tag,base,archer):
    """The occupied lining and floor must not leave the passenger on the bare cart."""
    wall=inside(base[ids],tri,uv,tag[ids]=="Body",len(image))&allow
    if not wall.any():raise ValueError("No lining")
    fit=plate.copy()
    fit[wall]=image[wall]
    for _ in range(2 if archer else 3):
        fit=balance(k,rays,links,fit,fit,allow,.072 if archer else .12,60 if archer else 65,85)
    if archer:
        # This version already has a separately restored inner face.
        fit[wall]=plate[wall]
    else:
        fit[wall]=lining(image[wall],fit[wall])
        metal=colour_mask(len(image),uv,tri,np.char.startswith(tag[ids],"Wheel."))&allow
        delta=fit[metal].astype(float)-plate[metal]
        y=delta.mean(1,keepdims=True)
        fit[metal]=np.clip(np.rint(plate[metal]+np.clip(y+np.clip(delta-y,-14,14),-70,70)),0,255)
    empty=image.copy()
    shared=allow&~wall&colour_mask(len(image),uv,tri,tag[ids]!="Deck")
    empty[shared]=apply_shift(image,fit,shared,40,14)
    if np.any(empty[wall]!=image[wall]) or np.any(fit[~allow]!=plate[~allow]):
        raise ValueError("Changed protected texture")
    return empty,fit