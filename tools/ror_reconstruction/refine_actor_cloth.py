"""Spatial sampling of the cloth behind the shafts on the horse's independent atlas."""
import numpy as np
from scipy.spatial import cKDTree
from scipy import ndimage as ndi

from night_hull import native,render
from refine_source import ROOT


def mapped(positions,tri,uv,size):
    # Rasterise the inverse UV mapping, including short seam edges. Two lookup
    # tables suffice for the three coordinates, measured in sprite pixels.
    lo=np.floor(positions.min(0))
    hi=np.ceil(positions.max(0))
    norm=(positions-lo)/(hi-lo)
    z=np.ones(len(positions))
    coords=np.column_stack([uv*(size-1),z])
    lut=np.zeros((256,256,3),np.uint8)
    lut[:,:,0]=np.arange(256)
    lut[:,:,1]=np.arange(256)[:,None]
    lib=native(ROOT)
    xy=render(lib,coords,tri,np.ascontiguousarray(norm[:,:2],np.float32),lut,size)
    yz=render(lib,coords,tri,np.ascontiguousarray(norm[:,1:],np.float32),lut,size)
    mask=xy[:,:,3]>0
    d,idx=ndi.distance_transform_edt(~mask,return_indices=True)
    pixels=np.nonzero(d<=1.55)
    source=tuple(idx[:,pixels[0],pixels[1]])
    point=np.column_stack([xy[source][:,:2],yz[source][:,1]])/255.*(hi-lo)+lo
    return pixels,point,d[pixels]


def recover(positions,tri,uv,image):
    # The earlier fused surface included dark and ochre pixels from the poles.
    # Transfer the unoccluded blue textile by local material and height.
    out=image.copy()
    pix,xyz,d=mapped(positions,tri,uv,len(image))
    x,y,z=xyz.T
    original=image[pix].astype(float)
    r,g,b=original.T
    offset=z-(70.-y*.391)
    def ease(t):
        t=np.clip(t,0.,1.)
        return t*t*(3.-2.*t)
    body=ease((abs(x)-12.)/7.)
    cloth=body*ease((-y-61.)/7.)*ease((y+114.)/11.)*ease((offset+21.)/6.)*ease((6.-offset)/5.)
    donor=(d==0)&(abs(x)>14.)&(y<-66.)&(y>-108.)&(b-r>45.)&(b-g>30.)&((offset>3.)|(offset<-15.))
    if donor.sum()<100:raise ValueError("Check fabric samples")
    # Median shade at each side of the old line. Keep low-frequency lighting
    # and reuse a measured high-frequency residual from nearby clean cloth.
    idx=cloth>0
    shades=[]
    for high in (False,True):
        ids=np.flatnonzero(donor&((offset>0)==high))
        snap=np.column_stack([np.sign(x)*20.,y,.23*x])
        nearest=cKDTree(snap[ids]).query(snap[idx],k=min(len(ids),64))[1]
        col=original[ids[nearest]]
        median=np.median(col,axis=1)
        grain=(col[:,0]-median).clip(-10.,10.)
        shades.append(median+grain*.46)
    alpha=ease((offset[idx]+18.)/23.)[:,None]
    tile=shades[0]+alpha*(shades[1]-shades[0])
    result=original.copy()
    w=cloth[idx,None]*(.77+.23*ease((58.+r[idx]-b[idx])/30.)[:,None])
    result[idx]+=w*(tile-result[idx])
    # Suppress high-frequency colour leaks on the shadowed underside of the
    # rump, disjoint from the lighter dappled patch above it.
    rear=(y>-48.)&(z>44.)&(z<109.)&(abs(x)<36.)
    query=np.flatnonzero(rear)
    source=np.flatnonzero(rear&(d==0))
    neighbours=cKDTree(xyz[source]).query(xyz[query],k=21)[1]
    central=np.median(original[source[neighbours]],axis=1)
    dev=np.max(abs(central-original[query]),axis=1)
    noisy=ease((dev-13.)/35.)*ease((y[query]+48.)/16.)*ease((109.-z[query])/16.)
    result[query]+=noisy[:,None]*(central-result[query])
    out[pix]=np.clip(np.rint(result),0,255).astype(np.uint8)
    return out,dict(donors=int(donor.sum()),cloth=int(idx.sum()),flecks=int((noisy>.5).sum()))