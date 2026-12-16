"""Locate remaining silhouette differences after import, using the rendered part IDs."""
import argparse

import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import torch

from night_review import font
from night_worker import save,sha
from refine_action_bundle import checked
from refine_cart_views import light,gpu,Kernels,project
from refine_rim_movie import TITLES
from refine_source import output_folder,discover,ASSETS,PixelCentre


def difference(pix,truth,table):
    hit=pix[:,:,0]>.5
    lost=truth&~hit
    extra=hit&~truth
    border=hit&~ndi.minimum_filter(hit,size=3)
    idx=np.argwhere(border)
    if not len(idx):raise ValueError("Empty silhouette")
    nearest=cKDTree(idx).query(np.argwhere(lost))[1]
    for j,u in enumerate([idx[nearest],np.argwhere(extra)]):
        q=pix[u[:,0],u[:,1]]
        part=np.rint(q[:,0]).astype(int)-1
        height=np.clip(np.int32(q[:,1]/30.),0,7)
        np.add.at(table[j],(part,height),1)
    if table.sum()!=(lost|extra).sum():raise ValueError("Incomplete difference")
    return hit,lost,extra


def map_cell(page,d,frame,hit,lost,extra):
    y,x=np.nonzero(hit|lost)
    canvas=np.where((hit|lost)[:,:,None],.65*frame[:,:,:3]+12.,[32.,46.,61.])
    canvas[lost]=[255,120,105]
    canvas[extra]=[66,244,195]
    sub=Image.fromarray(canvas.astype(np.uint8)).crop((x.min()-3,y.min()-3,x.max()+4,y.max()+4))
    sub.thumbnail((400,320))
    u=d//2%4*405
    v=100+d//8*350
    page.paste(sub,(u+(405-sub.width)//2,v+24+(320-sub.height)//2))
    pen=ImageDraw.Draw(page)
    pen.text((u+20,v),f"D{d:02}",font=font(17,True),fill="#f0f3f5")
    pen.text((u+90,v),f"− {lost.sum()}",font=font(17,True),fill="#ff7869")
    pen.text((u+190,v),f"+ {extra.sum()}",font=font(17,True),fill="#42f4c3")


def run(k,model,out,key):
    rec=checked(model,"actors.json")
    src=output_folder(rec["rig"],model.name)
    if rec["source"]!=sha(src/"result.json"):raise ValueError("Wrong rig")
    tag=np.load(src/"standing.npz")["roles"]
    pts=np.load(model/"blender.npy")
    f=np.load(src/"surface.npz")["f"]
    seq=PixelCentre(discover(ASSETS)[model.name])
    if not (0<=key<45 and len(pts)==45):raise ValueError("Check phase")
    c=np.load(src/"correction.npz")["base"][:,2]
    o=seq.orbit
    n=pts.shape[1]
    r=o.canvas_size
    cam=gpu(np.stack([np.column_stack([o.basis(d,30),[*o.anchor,0.]]) for d in range(32)]))
    classes,codes=np.unique(tag,return_inverse=True)
    if np.any(np.ptp(codes[f],axis=1)):raise ValueError("Mixed triangle")
    uf=gpu(np.stack([codes+1,c],axis=1))
    table=np.zeros((32,45,2,len(classes),8),dtype=np.int64)
    f=gpu(f,torch.int32)
    pts=gpu(pts)
    page=Image.new("RGB",(1620,1500),"#202e3d")
    pen=ImageDraw.Draw(page)
    pen.text((20,12),f"{TITLES[model.name]}   /   Фаза {key+1} из 45",font=font(29,True),fill="#f0f3f5")
    pen.text((20,58),"−   Не хватает в модели",font=font(21,True),fill="#ff7869")
    pen.text((395,58),"+   Лишнее в модели",font=font(21,True),fill="#42f4c3")
    pen.text((810,58),"Показаны 16 ракурсов из 32. Числа даны в пикселях.",font=font(21),fill="#bdcddd")
    for t in range(45):
        p,depth=project(k,pts[t:t+1],f,cam,r)
        data=torch.zeros((32,r,r,2),device="cuda")
        k.call("atlas_coords",len(f),32,1,p,f,depth,uf,data,n,len(f),r)
        pix=data.cpu().numpy()
        for d in range(32):
            frame=np.asarray(seq.frame(d,t))
            hit,lost,extra=difference(pix[d],frame[:,:,3]>127,table[d,t])
            if t==key and d%2==0:map_cell(page,d,frame,hit,lost,extra)
    out.mkdir(exist_ok=False,parents=True)
    page.save(out/"regions.png")
    np.savez(out/"zones.npz",classes=classes,counts=table)
    per_part=table.sum(-1).mean((0,1))
    parts={name:dict(missing=float(l),extra=float(e)) for name,l,e in zip(classes,*per_part,strict=True)}
    save(out/"regions.json",dict(source=sha(model/"actors.json"),phase=key+1,parts=parts,
         files={p.name:sha(p) for p in out.iterdir()}))
    print(model.name,[(name,round(l+e,1)) for name,l,e in zip(classes,*per_part,strict=True)],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("dest")
    parser.add_argument("--report",help="Choose the worst phase on the reimported model")
    parser.add_argument("names",nargs="+",choices=list(TITLES))
    args=parser.parse_args()
    light()
    k=Kernels()
    for unit in args.names:
        key={"chariot_archer":40,"chariot":43,"scythed_chariot":31}[unit]
        model=output_folder(args.model,unit)
        if args.report:
            report=checked(output_folder(args.report,unit),"audit.json")
            if report["source"]!=sha(model/"actors.json"):raise ValueError("Check phase source")
            key=report["summary"]["after"]["phase"]-1
        run(k,model,output_folder(args.dest,unit),key)