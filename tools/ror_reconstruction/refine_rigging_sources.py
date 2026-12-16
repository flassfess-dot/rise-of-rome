"""Recover trireme lifts from two independently timed sprite actions, without mixing poses."""
import argparse

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from night_worker import save,sha,throttle
from refine_actions import unpack,palette,decode_frame
from refine_source import ASSETS,discover,PixelCentre,output_folder
from refine_silhouette_fit import read


NAME="trireme"
TRAIN=tuple(d for d in range(32) if d%4!=3)
HELD=tuple(d for d in range(32) if d%4==3)
BOX=(187,62,563,286)


def fibres(pixels):
    rgb=pixels[:,:,:3].astype(float)
    alpha=pixels[:,:,3]>127
    red,green,blue=rgb.transpose(2,0,1)
    core=ndi.binary_opening(alpha,structure=np.ones((3,3),bool))
    mask=(red>67)&(red>1.17*blue)&(green>blue)&alpha&~ndi.maximum_filter(core,3)
    y,x=np.nonzero(mask)
    return np.column_stack([x,y])


def rays(points,basis,offset,sign):
    cams=[];pts=[]
    for d,xy in points.items():
        cams.extend([d]*len(xy))
        pts.append(xy-offset)
    cams=np.array(cams,dtype=int)
    coords=np.concatenate(pts)
    # Parameterize the 3D line at two lateral stations common to all views.
    segment=np.array([[-2.,4.,292.],[152.*sign,10.,263.]])
    for width in (12.,5.,3.,1.9,1.8):
        xy=segment@basis[:,:2].transpose(0,2,1)
        axes=xy[:,1]-xy[:,0]
        u=axes[cams]
        t=np.einsum("ij,ij->i",coords-xy[cams,0],u)/np.einsum("ij,ij->i",u,u)
        normals=u[:,::-1]*[1.,-1.]/np.linalg.norm(u,axis=1,keepdims=True)
        a=np.einsum("ij,ijk->ik",normals,basis[cams,:2])
        b=np.einsum("ij,ij->i",normals,coords)
        errors=b-(1.-t)*(a@segment[0])-t*(a@segment[1])
        valid=(abs(errors)<width)&(t>.07)&(t<.92)
        mat=np.column_stack([(1.-t[:,None])*a[:,1:],t[:,None]*a[:,1:]])
        sol,_,rank,_=np.linalg.lstsq(mat[valid],errors[valid],rcond=None)
        if rank!=4 or valid.sum()<100:raise ValueError("Insufficient line support")
        segment[:,1:]+=sol.reshape(2,2)
    return segment,[int(valid.sum()),float(abs(errors[valid]).mean())]


def profile(frame,ends):
    """Sample width only in open sky. Reject near-end and occluded measurements."""
    alpha=frame[:,:,3]>127
    clear=~ndi.maximum_filter(ndi.binary_opening(alpha,np.ones((3,3))),9)
    for a,b in ends:
        u=b-a
        length=np.linalg.norm(u)
        if length<42.:continue
        lo=np.maximum(np.floor(np.minimum(a,b)-5).astype(int),0)
        hi=np.minimum(np.ceil(np.maximum(a,b)+6).astype(int),alpha.shape[::-1])
        w=np.s_[lo[1]:hi[1],lo[0]:hi[0]]
        y,x=np.mgrid[w]
        along=((x-a[0])*u[0]+(y-a[1])*u[1])/length**2
        dist=abs((x-a[0])*u[1]-(y-a[1])*u[0])/length
        region=clear[w]&(along>.1)&(along<.86)&(dist<4.)
        mask=alpha[w]&region
        if region.sum()>60 and mask.sum()>12:
            yield float(8.*mask.sum()/region.sum()),float(dist[mask].mean()),frame[w][:,:,:3][mask]


def register(seq,idle,clip):
    orbit=seq.orbit
    basis=np.array([orbit.basis(i,30) for i in range(32)])
    offset=np.array(orbit.anchor)-BOX[:2]
    action=[]
    training=[]
    widths=[[],[]]
    colors=[]
    for t in range(seq.period):
        images=[np.asarray((seq.frame(d,t) if clip==0 else idle(d,t)).crop(BOX)) for d in range(32)]
        maps={d:fibres(images[d]) for d in TRAIN}
        pair,stats=zip(*(rays(maps,basis,offset,sign) for sign in (-1,1)))
        action.append(pair)
        training.extend(stats)
        for group,views in enumerate((TRAIN,HELD)):
            for d in views:
                for width,error,rgb in profile(images[d],np.asarray(pair)@basis[d,:2].T+offset):
                    widths[group].append([width,error])
                    if not group:colors.append(rgb)
    def report(measurements):
        width,error=np.array(measurements).T
        return dict(segments=len(width),width=float(np.median(width)),mae=float(error.mean()))
    stat=dict(fit=report(widths[0]),held=report(widths[1]),support=int(np.sum(training,axis=0)[0]))
    return np.array(action),stat,np.vstack(colors)


def run(inventory,version):
    unit=discover(ASSETS)[NAME]
    seq=PixelCentre(unit)
    origin=output_folder(inventory,NAME)/"sources.json"
    files=read(origin)["files"]
    other=next(f for f in files if f["action"]=="idle")
    idle=unit.sheet.parent/other["file"]
    if sha(idle)!=other["sha256"] or seq.period!=30:raise ValueError("Mismatched action")
    data,base,count=unpack(idle)
    indices=np.asarray(other["mapping"])
    if (indices.shape!=(32,seq.period) or indices.min()<0 or indices.max()>=count or
            len(np.unique(indices))!=32*seq.period):raise ValueError("Invalid idle mapping")
    pal=[palette(p) for p in unit.palettes]

    def picture(d,t):
        im,x,y=decode_frame(data,base+32*int(indices[d,t]),*pal,1)
        size=seq.orbit.canvas_size
        ox,oy=seq.orbit.anchor
        out=Image.new("RGBA",(size,size))
        out.paste(im,(int(ox+.5)-x,int(oy+.5)-y))
        return out

    lines=[]
    reports={}
    colors=[]
    for i,action in enumerate(("walk","idle")):
        fit,stats,rgb=register(seq,picture,i)
        lines.append(fit)
        reports[action]=stats
        colors.append(rgb)
        print(action,stats,flush=True)
    width=float(np.mean([s["fit"]["width"] for s in reports.values()]))
    color=np.median(np.vstack(colors),axis=0).astype(np.uint8)
    if not 2.1<width<2.6 or not np.isfinite(lines).all():raise ValueError("Check rigging scale")
    dest=output_folder(version,NAME)
    dest.mkdir(parents=True,exist_ok=False)
    np.save(dest/"lifts.npy",lines)
    save(dest/"record.json",dict(inventory=sha(origin),walk=sha(unit.sheet),idle=sha(idle),
        training=list(TRAIN),held=list(HELD),actions=reports,width=width,rgb=color.tolist(),
        files={"lifts.npy":sha(dest/"lifts.npy")}))
    print(width,color,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("inventory")
    parser.add_argument("version")
    args=parser.parse_args()
    throttle(2)
    run(args.inventory,args.version)