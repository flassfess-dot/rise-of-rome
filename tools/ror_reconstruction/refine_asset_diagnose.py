"""Audit exported GLBs against every sprite, keeping inconsistent source pixels in the scores."""
import argparse
import csv
import json
import time

import numpy as np
from PIL import Image
import torch

from night_hull import native
from night_review import pairs,playback
from night_worker import save,sha
from refine_cart_views import light
from refine_contours import Kernels,gpu
from refine_source import ROOT,ASSETS,PixelCentre,discover,output_folder
from refine_suite import verified

COLOURS=np.array([[14,24,36],[72,98,123],[255,182,70],[65,220,218],[255,103,156]],np.uint8)


def entries(label):
    src=output_folder(label,"table").parent.with_name(label+"_status.csv")
    with src.open(encoding="utf-8-sig",newline="") as stream:
        r=csv.reader(stream,delimiter=";")
        header=next(r)
        rows=list(r)
    if (header[4]!="IoU, %" or header[-1]!="SHA-256" or not rows or len(set(v[0] for v in rows))!=len(rows)
            or any(len(row)!=len(header) or len(row[-1])!=64 for row in rows)):
        raise ValueError("Check batch manifest")
    return src,sorted(rows,key=lambda a:float(a[4]))


def load_export(row,unit):
    name,version=row[:2]
    base=output_folder(version,name)
    if unit.name!=name:raise ValueError("Wrong unit")
    painted=(base/"colour.json").is_file()
    corrected=(base/"result.json").is_file() and (base/"surface.glb").is_file()
    if corrected:
        detail=json.loads((base/"result.json").read_bytes())
        src=output_folder(detail["rig"],name)
        cart="chariot" in name
        glb=base/("assembly.glb" if cart else "walk.glb")
        if (detail["name"]!=name or detail["files"][glb.name]!=row[-1] or
                any(sha(base/f)!=v for f,v in detail["files"].items())):
            raise ValueError("Stale fitted GLB")
        if cart:
            check=json.loads((base/"parts.json").read_bytes())
            if (check["source"]!=sha(base/"walk.glb") or check["output"]!=row[-1]):
                raise ValueError("Different assembly")
        seq=PixelCentre(unit)
        track=playback(base/"walk.glb")
    elif painted:
        from refine_cart_palette_review import load_item
        seq,track,atlas,values,info,_=load_item(base,unit)
        src=output_folder(info["rig"],name)
        glb=base/"assembly.glb"
        track=(*track[:3],atlas,track[4])
    else:
        glb=base/"walk.glb"
        src=base
        seq=PixelCentre(unit)
        track=playback(glb)
    if sha(glb)!=row[-1] or not verified(src):raise ValueError("Unverified model")
    rec=json.loads((src/"report.json").read_bytes())
    if (rec["registration"]!=json.loads(json.dumps(seq.manifest())) or rec["angle"]!=30
            or len(track[0])!=seq.period or int(row[3])!=32*seq.period):
        raise ValueError("Different phase or camera mapping")
    scores=np.asarray(json.loads(((base if corrected else src)/"scores.json").read_bytes())["values"],float)[:,:,1].copy()
    if painted:scores[:,:,2]=values[:,:,1]
    if scores.shape!=(32,seq.period,3) or not np.isfinite(scores).all():
        raise ValueError("Incomplete scores")
    stats=[scores[:,:,0].mean()*100.,scores[:,:,0].min()*100.,scores[:,:,2].mean()]
    if not np.allclose(stats,[float(row[k]) for k in (4,5,7)],rtol=0.,atol=.000006):
        raise ValueError("Stale batch metrics")
    return seq,track,scores,glb


class Support:
    """Cache two-pixel dilations once per phase. Only test missed source pixels."""
    def __init__(self,k,seq):
        o=seq.orbit
        cams=np.stack([np.column_stack([o.basis(d,30),[*o.anchor,0]]) for d in range(32)])
        b=cams[:,:,:3]
        if not np.allclose(b@b.transpose(0,2,1),np.eye(3),atol=.00001):raise ValueError("Camera is not orthonormal")
        self.cams=gpu(cams)
        self.radius=int(np.ceil(np.linalg.norm(np.maximum(np.abs(o.volume_min),np.abs(o.volume_max)))))+2
        self.k=k
        self.size=o.canvas_size
        self.data=[]
        # Width five matches refine_consistency.conflicts(footprint=True).
        for p in range(seq.period):
            truth=np.stack([np.asarray(seq.frame(d,p).getchannel("A"))>127 for d in range(32)])
            expanded=torch.nn.functional.max_pool2d(gpu(truth),5,stride=1,padding=2)
            self.data.append(expanded.to(torch.int32).contiguous())

    def votes(self,d,p,lost):
        s=self.size
        y,x=np.where(lost)
        rays=np.column_stack([np.full(len(y),d),y,x])
        if not len(rays):return np.empty(0,np.int32)
        out=torch.empty(len(rays),dtype=torch.int32,device="cuda")
        self.k.call("ray_conflict",128*len(rays),1,1,gpu(rays,torch.int32),self.cams,self.data[p],
                    out,len(rays),s,self.radius,32)
        return out.cpu().numpy()


def classify(a,b,counts):
    lost=a&~b
    added=b&~a
    common=a&b
    if len(counts)!=int(lost.sum()) or np.any((counts<0)|(counts>=32)):
        raise ValueError("Invalid ray count")
    chart=np.zeros(a.shape,np.uint8)
    chart[common]=1
    chart[lost]=np.where(counts>=3,4,2)
    chart[added]=3
    return chart,[int(common.sum()),len(counts),int(added.sum()),int((counts>=3).sum()),int((counts>=6).sum())]


def measure(pair,d,p,support,expected):
    ref,model=map(np.asarray,pair)
    a,b=ref[:,:,3]>127,model[:,:,3]>127
    mask,counts=classify(a,b,support.votes(d,p,a&~b))
    iou=counts[0]/max(1,sum(counts[:3]))
    error=np.abs(ref[mask==1,:3].astype(float)-model[mask==1,:3]).mean()
    if not np.isfinite(error) or abs(iou-expected[0])>1.e-8 or abs(error-expected[2])>1.e-6:
        raise ValueError(f"Different GLB projection at {d}/{p} {iou} {error} versus {expected}")
    y,x=np.where(mask)
    box=int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)
    view=[]
    for im in pair:
        piece=im.crop(box)
        fg=Image.new("RGB",piece.size,"#0e1824")
        fg.paste(piece,(0,0),piece)
        view.append(fg)
    view.append(Image.fromarray(COLOURS[mask[box[1]:box[3],box[0]:box[2]]]))
    return view,box,[*counts,float(error)]


def pack(cells,path):
    x,y=np.min([b[:2] for pics,b,row in cells],axis=0)-2
    w,h=np.max([b[2:] for pics,b,row in cells],axis=0)-[x,y]+2
    columns=min(5,15000//(3*w))
    if columns<1 or h*((len(cells)+columns-1)//columns)>16000:
        raise ValueError("Atlas too large")
    size=int(w*3*columns),int(h*((len(cells)+columns-1)//columns))
    page=Image.new("RGB",size,"#0e1824")
    for p,(pics,box,_) in enumerate(cells):
        for slot,img in enumerate(pics):
            page.paste(img,(int((p%columns*3+slot)*w+box[0]-x),int(p//columns*h+box[1]-y)))
    page.save(path,lossless=True,quality=100,method=0)
    with Image.open(path) as check:
        if check.size!=size or check.convert("RGB").tobytes()!=page.tobytes():
            raise ValueError("Lossy review image")
    return dict(width=int(w),height=int(h),columns=int(columns),origin=[int(x),int(y)],
                sha256=sha(path),frames=[row for _,_,row in cells])


def audit(lib,k,unit,row,out,digest):
    dest=output_folder(out,row[0])
    path=dest/"audit.json"
    if path.is_file():
        last=json.loads(path.read_bytes())
        if (last["table"]!=digest or last["model"]!=row[-1] or len(last["views"])!=32
                or any(sha(dest/f"D{d:02}.webp")!=m["sha256"] for d,m in enumerate(last["views"]))):
            raise ValueError("Different snapshot in output directory")
        print("checked",row[0],flush=True)
        return
    begin=time.monotonic()
    seq,track,scores,glb=load_export(row,unit)
    support=Support(k,seq)
    dest.mkdir(parents=True,exist_ok=True)
    views=[]
    for d in range(32):
        cells=[measure(pair,d,p,support,scores[d,p]) for p,pair in enumerate(pairs(lib,seq,track,30,d))]
        if len(cells)!=seq.period:raise ValueError("Missing frames")
        info=pack(cells,dest/f"D{d:02}.webp")
        views.append(info)
        if d%8==0:print("render",row[0],d,round(time.monotonic()-begin,1),flush=True)
    table=np.asarray([v["frames"] for v in views])
    total=table.sum((0,1))
    d,p=np.unravel_index(scores[:,:,0].argmin(),scores.shape[:2])
    report=dict(name=row[0],model=row[-1],file=glb.relative_to(ROOT/"experiments").as_posix(),table=digest,
                registration=seq.manifest(),period=seq.period,depth=support.radius,dilation=2,
                fields=["common","lost","added","blocked3","blocked6","rgb_mae"],views=views)
    save(path,report)
    print("finished",row[0],round(time.monotonic()-begin,2),total[1:5].astype(int).tolist(),
          "worst",int(d),int(p)+1,table[d,p,:5].astype(int).tolist(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("out")
    parser.add_argument("units",nargs="*")
    args=parser.parse_args()
    light()
    src,rows=entries(args.label)
    required=set(args.units)
    if required-{r[0] for r in rows}:raise ValueError("Unknown unit in batch")
    units=discover(ASSETS)
    k=Kernels()
    lib=native(ROOT)
    digest=sha(src)
    for row in rows:
        if required and row[0] not in required:continue
        audit(lib,k,units[row[0]],row,args.out,digest)
        torch.cuda.empty_cache()