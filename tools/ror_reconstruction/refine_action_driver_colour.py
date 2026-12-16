"""Evaluate the driver's RGB on identical, visible source pixels before and after the edit."""
import argparse
import csv
from io import StringIO
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from night_hull import native,render
from night_review import playback
from night_worker import save,sha,throttle
from refine_export import metrics
from refine_silhouette_fit import read
from refine_source import ROOT,ASSETS,PixelCentre,discover,output_folder
from rig_gltf import read_mesh


def compare(previous,updated,fit,out):
    name="chariot_archer"
    a,b,dest=[output_folder(v,name) for v in (previous,updated,out)]
    files=[f/"walk.glb" for f in (a,b)]
    hashes=[sha(f) for f in files]
    seq=PixelCentre(discover(ASSETS)[name])
    o=seq.orbit
    old,new=[playback(path) for path in files]
    v=read_mesh(files[0])[0]
    if (not np.array_equal(old[1],new[1]) or not np.array_equal(old[2],new[2])
            or not np.array_equal(v,read_mesh(files[1])[0])):raise ValueError("Incompatible exports")
    with np.load(a/"correction.npz") as pack:
        dist,weld=cKDTree(pack["base"]).query(v/o.meters_per_pixel)
    if dist.max()>.0004:raise ValueError("Check seam")
    with np.load(a/"standing.npz") as pack:driver=pack["roles"][weld]=="Driver"
    if np.ptp(driver[old[1]].astype(int),axis=1).any():raise ValueError("Mixed roles")
    if not np.array_equal(old[0][:,~driver],new[0][:,~driver]):raise ValueError("Chariot motion changed")
    lut=np.zeros((256,256,3),np.uint8)
    lut[:,:,0]=np.arange(256,dtype=np.uint8)[None]
    lut[:,:,1]=np.arange(256,dtype=np.uint8)[:,None]
    label=np.ascontiguousarray(np.column_stack([driver,driver&(v[:,2]/o.meters_per_pixel>122.)]),np.float32)
    lib=native(ROOT)
    data=np.zeros((32,seq.period,2,3))
    scores=np.zeros((32,seq.period,2,3))
    output=StringIO()
    table=csv.writer(output,delimiter=";")
    table.writerow(["Направление","Фаза","Область","Общие видимые пиксели","Ошибка RGB до","После"])
    for d in range(32):
        basis=o.basis(d,30)
        for i in range(seq.period):
            target=seq.frame(d,i)
            rgb=np.asarray(target)
            materials=[]
            for j,(pts,f,u,t,_) in enumerate((old,new)):
                q=(pts[i]/o.meters_per_pixel)@basis.T
                q[:,:2]+=o.anchor
                hit=render(lib,q,f,label,lut,o.canvas_size)
                pic=render(lib,q,f,u,t,o.canvas_size)
                scores[d,i,j]=metrics(target,Image.fromarray(pic))
                materials.append((hit[:,:,:2]>127,abs(rgb[:,:,:3].astype(int)-pic[:,:,:3]).mean(2)))
            mask=materials[0][0]&materials[1][0]&(rgb[:,:,3:]>127)
            for k,region in enumerate(("Возница","Верх тела")):
                m=mask[:,:,k]
                if not m.any():raise ValueError("No useful pixels")
                data[d,i,k]=[m.sum(),*[error[m].mean() for _,error in materials]]
                table.writerow([d,i+1,region,int(m.sum()),*data[d,i,k,1:]])
    ref=np.asarray(read(a/"scores.json")["values"])[:,:,1]
    if not np.array_equal(ref,scores[:,:,0]) or hashes!=[sha(f) for f in files]:
        raise ValueError("Different source")
    if not np.array_equal(scores[:,:,1,0],np.load(output_folder(fit,name)/"projected.npy")):
        raise ValueError("Silhouettes changed")
    dest.mkdir(parents=True,exist_ok=False)
    (dest/"compare.csv").write_bytes(output.getvalue().encode("utf-8-sig"))
    np.savez(dest/"paired.npz",shared=data,complete=scores)
    def report(group):
        n,x,y=group.transpose(2,0,1)
        return dict(pixels=int(n.sum()),before=float(x.mean()),after=float(y.mean()),
                    weighted=[float(np.average(v,weights=n)) for v in (x,y)],
                    improved=int((y<x).sum()),better_views=int((y.mean(1)<x.mean(1)).sum()))
    result=dict(driver=report(data[:,:,0]),upper=report(data[:,:,1]),
                rgb=scores[:,:,:,2].mean((0,1)).tolist(),iou=scores[:,:,:,0].mean((0,1)).tolist(),
                better_rgb=int((scores[:,:,1,2]<scores[:,:,0,2]).sum()))
    save(dest/"report.json",dict(files={f.name:sha(f) for f in dest.iterdir()},sources=hashes,measurements=result))
    print(result,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("previous","updated","fit","out"):parser.add_argument(key)
    args=parser.parse_args()
    throttle(2)
    compare(args.previous,args.updated,args.fit,args.out)