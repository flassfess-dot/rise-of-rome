"""Recover detached running gear in a fall from the registered turntable views."""
import argparse
import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as ndi
import torch

from night_review import font
from night_worker import save,sha
from refine_actions import Clip
from refine_cart_views import light,gpu
from refine_silhouette_fit import read
from refine_source import ASSETS,PixelCentre,discover,output_folder
from refine_waist_sources import UNITS


def points(alpha,basis,xy,lo,hi):
    # A two-pixel block is a candidate if one of its voxels could be opaque
    # in at least 30 images. Refine possible blocks at sprite resolution.
    mask=gpu(alpha,torch.uint8)
    dil=gpu(ndi.maximum_filter(alpha,(1,5,5)),torch.uint8)
    grid=gpu(basis[:,:2].reshape(64,3).T)
    off=gpu(np.broadcast_to(xy,(32,2)).reshape(64))
    def votes(p,field):
        rec=[]
        for q in p.split(100000):
            x,y=(q@grid+off).floor().long().reshape(len(q),32,2).unbind(2)
            inside=(x>=0)&(x<alpha.shape[2])&(y>=0)&(y<alpha.shape[1])
            rows=field[torch.arange(32,device=p.device),y.clamp(0,alpha.shape[1]-1),x.clamp(0,alpha.shape[2]-1)]
            rec.append((rows*inside).sum(1))
        return torch.cat(rec)
    small=gpu(np.indices((2,2,2)).reshape(3,-1).T.copy())
    span=[np.arange(a,b,2,dtype=np.float32) for a,b in zip(lo,hi)]
    plane=gpu(np.array(np.meshgrid(*span[:2])).reshape(2,-1).T.copy())
    result=[]
    for group in np.array_split(span[2],8):
        q=plane.repeat(len(group),1)
        z=gpu(group).repeat_interleave(len(plane))
        p=torch.column_stack((q,z))
        p=(p[votes(p+.5,dil)>=30,None]+small).reshape(-1,3)
        count=votes(p,mask)
        ok=count>=30
        result.append(torch.column_stack([p[ok],count[ok]]).cpu().numpy())
    return np.vstack(result).astype(np.int16)


def snapshot(c,dest,phase):
    seq=PixelCentre(c.unit)
    basis=np.stack([seq.orbit.basis(d,30) for d in range(32)])
    raw=[c.image(d,phase-1) for d in range(32)]
    bounds=np.array([(x,y,im.width-x,im.height-y) for im,x,y in raw])
    x,y,r,b=bounds.max(0)+6
    xy=np.array([x,y])
    ims=[c.crop(d,phase-1,-xy,(x+r,y+b)) for d in range(32)]
    masks=np.stack([np.asarray(im.getchannel("A"))>127 for im in ims])
    if masks[:,[0,-1]].any() or masks[:,:,[0,-1]].any():raise ValueError("Check bounds")
    extent=max(x,r)+4
    out=points(masks,basis,xy,[-extent,-extent,-48],[extent,extent,306])
    if len(out)<5000:raise ValueError("Not a common projection")
    np.savez_compressed(dest/f"view{phase:02}.npz",points=out)
    print(c.unit.name,phase,len(out),out.min(0),out.max(0),flush=True)
    cloud=out[out[:,3]>=31,:3]
    tile=Image.new("RGB",(1560,1140),"#182633")
    pen=ImageDraw.Draw(tile)
    for i,(l,r) in enumerate([(0,1),(1,2),(0,2)]):
        a,b=cloud[:,[l,r]].T
        a,b=a.astype(int),b.astype(int)
        u=780*(i%2)+390
        w=570*(i//2)+(282 if r==1 else 430)
        canvas=np.zeros((570,780,3),np.uint8)
        x,y=a+390,(b+282 if r==1 else -b+430)
        ok=(x>0)&(x<780)&(y>0)&(y<570)
        canvas[y[ok],x[ok]]=[231,219,192]
        tile.paste(Image.fromarray(canvas),(u-390,570*(i//2)))
        pen.text((u-370,570*(i//2)+10),"XYZ"[l]+" / "+"XYZ"[r],font=font(22))
        for t in range(-300,350,50):
            pen.text((u+t,w),str(t),fill="#ae6031",font=font(12))
            pen.text((u,w+(t if r==1 else -t)),str(t),fill="#ae6031",font=font(12))
    for j,d in enumerate([24,0]):
        im=ims[d]
        im=im.crop(im.getbbox())
        tile.paste(im,(795+j*380,644),im)
    tile.save(dest/f"view{phase:02}.png")


def main(catalog,source,name,phases):
    unit=discover(ASSETS)[name]
    dest=output_folder(source,name)
    dest.mkdir(exist_ok=False,parents=True)
    rows=read(output_folder(catalog,"actions")/"catalog.json")["files"]
    rec,=[r for r in rows if r["name"]==name and r["action"]=="death"]
    c=Clip(rec,unit)
    for phase in phases:snapshot(c,dest,phase)
    save(dest/"data.json",dict(source=rec,phases=phases,files={p.name:sha(p) for p in dest.iterdir()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("output")
    parser.add_argument("names",nargs="+",choices=UNITS)
    parser.add_argument("--phases",nargs="+",type=int,default=[17,25,45])
    args=parser.parse_args()
    light()
    for name in args.names:main(args.catalog,args.output,name,args.phases)