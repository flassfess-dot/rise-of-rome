"""Inventory compatible actions by exact unit and recording, without folding one-shot clips."""
import argparse
import csv
import re
import struct
import zlib

import lz4.block
import numpy as np
from PIL import Image

from night_source import graphic_record
from night_worker import save,sha,throttle
from refine_source import ASSETS,discover,output_folder,split_blocks
from sprites import decode_frame,palette

PATTERN=re.compile(r"([au])_all_(.+)_(walk|trot|idle|run|attack|convert|gather|cut|task|build|chop|carry|death|decay)(aa|[abc])?_?(_gold|_stone)?_x4",re.I)
ONCE=("death","decay")
LOOP=("walk","trot","run","idle")


def unpack(path):
    blob=path.read_bytes()
    if blob[:4]==b"4.2P":
        blob=lz4.block.decompress(blob[8:],uncompressed_size=struct.unpack_from("<I",blob,4)[0])
    if blob[:4] not in (b"4.0X",b"4.1X"):raise ValueError("Check main layer for "+path.name)
    offset=struct.unpack_from("<I",blob,16)[0]
    count=struct.unpack_from("<H",blob,4)[0]
    if not count or offset<32 or offset+32*count>len(blob):raise ValueError("Invalid frame table")
    return blob,offset,count


def metadata(path,records,search):
    data=graphic_record(path,records,search)
    if data is None:return None
    n,v,_,seconds=data
    ms=round(seconds*1000.,5) if 0.<seconds<5. else None
    return n,v,ms


def resolve(stem,units):
    match=PATTERN.fullmatch(stem.lower())
    if not match:return None
    prefix,name,action,suffix,resource=match.groups()
    if name not in units or not units[name].sheet.name.lower().startswith(prefix+"_all_"):return None
    return name,action,(suffix or "")+(resource or "")


def status(action,meta,count,flags):
    if meta is None:return "unlisted"
    n,v,ms=meta
    if v!=32 or n<1 or n>300:return "layout"
    if not flags:return "format"
    if count<v*n or count>v*(n+2) or (n==1 and count!=v):return "layout"
    if n>1 and not ms:return "timing"
    return "registered" if count==v*n else "align"


def scan(assets=ASSETS):
    units=discover(assets)
    records=zlib.decompress((assets.parent/"Data/empires.dat").read_bytes(),-15)
    search=records.lower()
    rows=[]
    for file in sorted((assets/"SLP").glob("*_x4.SLP")):
        tag=resolve(file.stem,units)
        if not tag:continue
        name,action,variant=tag
        meta=metadata(file,records,search)
        try:
            data,base,count=unpack(file)
        except ValueError:
            if meta is not None:raise
            with file.open("rb") as stream:data=stream.read(4)
            base=count=0
        flags=sorted(set(struct.unpack_from("<I",data,base+32*j+12)[0] for j in range(count)))
        ok=bool(flags) and all(f>>16==1 and f&7!=7 for f in flags)
        state=status(action,meta,count,ok)
        n,v,ms=meta or (None,None,None)
        mode="static" if n==1 else ("one_shot" if action in ONCE else "loop" if action in LOOP else "event")
        rows.append(dict(name=name,group=units[name].group,action=action,variant=variant,mode=mode,
                         file=file.name,sha256=sha(file),version=data[:4].decode("ascii","replace"),flags=flags,
                         state=state,frames=n,views=v,ms=ms,count=count))
    return rows


def inventory(out):
    folder=output_folder(out,"actions")
    if folder.exists():raise FileExistsError(folder)
    rows=scan()
    accepted=[r for r in rows if r["state"] in ("registered","align")]
    units=discover(ASSETS)
    expected={u.sheet.name for u in units.values()}
    if not expected.issubset({r["file"] for r in accepted}):raise ValueError("Lost walking sources")
    folder.mkdir(parents=True)
    save(folder/"catalog.json",dict(files=rows,units=sorted(units),data=sha(ASSETS.parent/"Data/empires.dat")))
    with (folder/"catalog.csv").open("x",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    for group in [accepted,[r for r in accepted if r["group"]!="pilots"]]:
        print("Units",len(set(r["name"] for r in group)),len(group),sum(r["count"] for r in group))
        for action in sorted({r["action"] for r in group}):
            subset=[r for r in group if r["action"]==action]
            print(action,len(subset),sum(r["count"] for r in subset))
    print("Review manually",[(r["name"],r["action"],r["state"],r["count"],r["flags"]) for r in rows if r not in accepted])


def recording(rows,name,action):
    options=[row for row in rows if row["name"]==name and row["action"]==action
             and row["state"] in ("registered","align")]
    if len(options)!=1:raise ValueError(f"Expected one approved recording of {name} {action}")
    return options[0]


class Clip:
    """Preserve the hotspot, all raw indices and original timing for one recording."""
    def __init__(self,row,unit):
        self.row=row
        self.unit=unit
        self.path=unit.sheet.parent/row["file"]
        if (row["name"]!=unit.name or row["state"] not in ("registered","align")
                or sha(self.path)!=row["sha256"]):
            raise ValueError("Unverified clip")
        self.data,self.base,n=unpack(self.path)
        if n!=row["count"] or row["views"]!=32:raise ValueError("Unexpected frame count")
        self.pal=[palette(p) for p in unit.palettes]
        self.period=row["frames"]
        self.bounds=list(range(0,n+1,self.period))
        if n==32*self.period:
            self.mapping=np.arange(n).reshape(32,self.period)
        else:
            self.mapping,self.bounds=self.align(n)
        if len(np.unique(self.mapping))!=self.mapping.size:raise ValueError("Repeated raw index")

    def raw(self,i):
        if not 0<=i<self.row["count"]:raise IndexError(i)
        return decode_frame(self.data,self.base+32*int(i),*self.pal,1)

    def align(self,n):
        """Keep all extra indices in the manifest, avoid shifting non-cyclic death clips."""
        info=[struct.unpack_from("<4i",self.data,self.base+i*32+16) for i in range(n)]
        w,h,x,y=np.asarray(info).T
        left,right,top,bottom=x.max(),(w-x).max(),y.max(),(h-y).max()
        delta,skip=np.zeros(n),np.zeros(n)
        prev=older=None
        for i in range(n):
            im,hx,hy=self.raw(i)
            tile=Image.new("RGBA",(left+right,top+bottom))
            tile.paste(im,(left-hx,top-hy))
            stamp=np.asarray(tile.resize((82,82),Image.Resampling.BOX),np.int16)
            if prev is not None:delta[i]=np.abs(stamp-prev).mean()
            if older is not None:skip[i]=np.abs(stamp-older).mean()
            older,prev=prev,stamp
        return split_blocks(delta,self.period,skip=skip)

    def image(self,d,p):
        if not 0<=d<32 or not 0<=p<self.period:raise IndexError((d,p))
        return self.raw(self.mapping[d,p])

    def crop(self,d,p,origin,size):
        im,x,y=self.image(d,p)
        tile=Image.new("RGBA",size)
        tile.paste(im,(-int(origin[0])-x,-int(origin[1])-y))
        return tile

    def manifest(self):
        omitted=np.setdiff1d(np.arange(self.row["count"]),self.mapping).tolist()
        return dict(sheet=self.row,indices=self.mapping.tolist(),omitted=omitted,bounds=self.bounds)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("edition")
    args=parser.parse_args()
    throttle(1)
    inventory(args.edition)