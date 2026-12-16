"""Audit all extra recordings by hotspot, appearance and direction before reusing a sample."""
import argparse
from collections import Counter
import hashlib
import json
import struct
import time

import numpy as np

from night_worker import save,sha,throttle
from refine_actions import Clip
from refine_source import ASSETS,PixelCentre,discover,output_folder

HOLD=tuple(range(2,32,4))
FIT=tuple(d for d in range(32) if d not in HOLD)


def stamp(raw):
    """Fingerprint a registered projection, ignoring transparent padding."""
    im,x,y=raw
    box=im.getchannel("A").getbbox()
    if box is None:return "empty",None
    left,top,right,bottom=box
    a=np.asarray(im.crop(box)).copy()
    a[a[:,:,3]==0]=0
    offset=(left-x,top-y,right-x,bottom-y)
    h=hashlib.sha256(struct.pack("<4i",*offset))
    h.update(a)
    return h.hexdigest(),(offset,a[:,:,3]>127)


def pack(raw,bounds):
    key,view=stamp(raw)
    if view is None:return key,0
    (x,y,r,b),alpha=view
    left,top,right,bottom=bounds
    if not (left<=x<r<=right and top<=y<b<=bottom):raise ValueError("Clipped source")
    mask=np.zeros((b-y,right-left),np.uint8)
    mask[:,x-left:r-left]=alpha
    return key,int.from_bytes(np.packbits(mask,bitorder="little"),"little")<<((y-top)*(right-left))


def pairwise(a,b,views):
    # Compare one common pose across directions. Never select one phase per camera.
    rows=[]
    for d in views:
        x=a[d]
        ix=(x&b[d]).bit_count()
        total=x.bit_count()+b[d].bit_count()-ix
        if total:rows.append(ix/total)
    return sum(rows)/len(rows) if rows else 0.


def match(reference,frame):
    scores=[pairwise(p,frame,FIT) for p in reference]
    j=max(range(len(scores)),key=scores.__getitem__)
    return j,scores[j],pairwise(reference[j],frame,HOLD)


def rectangle(records):
    a=np.asarray(records,dtype=int)
    w,h,x,y=a.T
    return -int(x.max()),-int(y.max()),int((w-x).max()),int((h-y).max())


def data(name,unit,rows):
    # Use the actual registered walk, including any clock correction from the rig.
    walk,=[r for r in rows if r["file"]==unit.sheet.name]
    if sha(unit.sheet)!=walk["sha256"]:raise ValueError("Changed walk")
    seq=PixelCentre(unit)
    order={"idle":0,"attack":1,"death":3,"decay":4}
    extra=sorted([r for r in rows if r!=walk],key=lambda r:(order.get(r["action"],2),r["file"]))
    clips=[Clip(r,unit) for r in extra]
    geom=[(im.width,im.height,x,y) for im,x,y in seq.images]
    for c in clips:
        geom.extend(struct.unpack_from("<4i",c.data,c.base+32*i+16) for i in range(c.row["count"]))
    bounds=rectangle(geom)
    reference=[]
    envelope=[0]*32
    first={}
    counts=Counter()
    records=[]
    for clip in [None,*clips]:
        src=walk if clip is None else clip.row
        mapping=seq.index if clip is None else clip.mapping
        if mapping.shape[0]!=32 or mapping.size!=np.unique(mapping).size:raise ValueError("Bad camera layout")
        item=dict(file=src["file"],action=src["action"],sha256=src["sha256"],ms=src["ms"],
                  mode=src["mode"],mapping=mapping.tolist(),state=src["state"],
                  omitted=np.setdiff1d(np.arange(src["count"]),mapping).tolist(),phases=[])
        for i in range(mapping.shape[1]):
            bits=[]
            ids=[]
            for d in range(32):
                raw=(seq.images[d*unit.frames+(i+d*seq.shift)%seq.period] if clip is None else clip.image(d,i))
                key,mask=pack(raw,bounds)
                ids.append(key)
                if mask:counts[d,key]+=1
                bits.append(mask)
            signature=hashlib.sha256("|".join(ids).encode("ascii")).hexdigest()
            phase=dict(phase=i+1,digest=signature,duplicate=first.get(signature),images=ids,
                       pixels=sum(b.bit_count() for b in bits))
            first.setdefault(signature,[src["file"],i+1])
            if clip is None:
                reference.append(bits)
                for d,b in enumerate(bits):envelope[d]|=b
            else:
                j,score,test=match(reference,bits)
                phase.update(walk=j+1,training=score,held=test,
                             outside=sum((b&~e).bit_count() for b,e in zip(bits,envelope)))
            item["phases"].append(phase)
        records.append(item)
    for item in records:
        for ph in item["phases"]:
            ph["occurrences"]=[counts[d,key] if key!="empty" else 0 for d,key in enumerate(ph["images"])]
    return dict(name=name,shift=seq.shift,bounds=bounds,unique=len(counts),files=records)


def selection(catalog,units):
    table=output_folder(catalog,"actions")/"catalog.json"
    records=json.loads(table.read_bytes())
    if records["data"]!=sha(ASSETS.parent/"Data/empires.dat"):raise ValueError("Changed timing table")
    rows={n:[] for n,u in units.items() if u.group!="pilots"}
    for row in records["files"]:
        if row["name"] in rows and row["state"] in ("registered","align"):
            rows[row["name"]].append(row)
    if not all(rows.values()):raise ValueError("Missing units")
    return sha(table),rows


def collect(catalog,out,shard,total):
    units=discover(ASSETS)
    key,selection_rows=selection(catalog,units)
    for name in sorted(selection_rows)[shard::total]:
        start=time.monotonic()
        path=output_folder(out,name)/"sources.json"
        if path.exists():
            if json.loads(path.read_bytes())["catalog"]!=key:raise ValueError("Changed sources")
            continue
        result=data(name,units[name],selection_rows[name])
        path.parent.mkdir(parents=True,exist_ok=True)
        result["catalog"]=key
        save(path,result)
        print("checked",len(result["files"]),name,result["unique"],round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("out")
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--total",type=int,default=1)
    args=parser.parse_args()
    if not 0<=args.shard<args.total:parser.error("Check worker index")
    throttle(1)
    collect(args.catalog,args.out,args.shard,args.total)