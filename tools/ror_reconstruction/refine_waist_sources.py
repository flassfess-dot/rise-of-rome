"""Audit every chariot sheet and cache hotspot-registered crops of the driver well."""
import argparse
import hashlib
import numpy as np
from PIL import Image
from night_worker import sha,save,throttle
from refine_actions import Clip
from refine_silhouette_fit import read
from refine_source import ASSETS,discover,output_folder,PixelCentre

UNITS=("chariot_archer","chariot","scythed_chariot")
MIDDLE={"chariot_archer":39.,"chariot":64.,"scythed_chariot":70.}
SIZE=160


def centre(name):
    return np.array([-4.,MIDDLE[name],107.])


def cameras(seq):
    o=seq.orbit
    basis=np.stack([o.basis(d,30) for d in range(32)])
    offset=np.rint((basis@centre(seq.unit.name))[:,:2]/4.).astype(int)*4-SIZE//2
    mats=np.concatenate([basis,np.column_stack([-.5-offset,np.zeros(32)])[:,:,None]],axis=2)
    return mats,offset


def collect(unit,source,dest):
    name=unit.name
    dest.mkdir(exist_ok=False,parents=True)
    records=[r for r in read(output_folder(source,"actions")/"catalog.json")["files"] if r["name"]==name]
    seq=PixelCentre(unit)
    cams,offset=cameras(seq)
    np.savez(dest/"cameras.npz",cams=cams,offset=offset,shift=seq.shift,index=seq.index)
    sheets=[]
    for action in ("walk","death","decay","idle","attack"):
        row,=[r for r in records if r["action"]==action]
        if row["count"]!=row["frames"]*32:raise ValueError("Check count and mapping")
        for scale in (4,2,1):
            path=unit.sheet.parent/row["file"].replace("_x4","_x"+str(scale))
            record=dict(row,file=path.name,sha256=sha(path))
            if scale==4 and row!=record:raise ValueError("Changed source")
            ratio=4//scale
            clip=Clip(record,unit)
            side=SIZE//ratio
            tile=np.empty((32,clip.period,side,side,4),np.uint8)
            signs=[]
            for d in range(32):
                for i in range(clip.period):
                    index=int(seq.index[d,i]) if action=="walk" else int(clip.mapping[d,i])
                    if scale==4 and action=="walk":im,x,y=seq.images[index]
                    else:im,x,y=clip.raw(index)
                    token=hashlib.sha256(np.array([x,y,*im.size],"<i4").tobytes()+im.tobytes()).hexdigest()
                    signs.append(token)
                    frame=Image.new("RGBA",(side,side))
                    u,w=offset[d]//ratio
                    frame.paste(im,(-x-u,-y-w))
                    tile[d,i]=np.asarray(frame)
                    if action=="death" and scale==4 and d in (0,8,16,24,21,27):
                        im.save(dest/f"D{d:02}_{i+1:02}.png")
            filename=f"{action}_{scale}.npy"
            np.save(dest/filename,tile)
            data=dict(file=path.name,source=record["sha256"],action=action,scale=scale,crops=filename,
                      sha256=sha(dest/filename),images=len(signs),distinct=len(set(signs)),signatures=signs)
            sheets.append(data)
            print(name,action,scale,"distinct",data["distinct"],flush=True)
    if len(sheets)!=15:raise ValueError("Missing sheet")
    save(dest/"data.json",dict(unit=name,cameras=sha(dest/"cameras.npz"),sheets=sheets))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("catalog","output"):parser.add_argument(arg)
    parser.add_argument("unit",choices=UNITS)
    args=parser.parse_args()
    throttle(1)
    collect(discover(ASSETS)[args.unit],args.catalog,output_folder(args.output,args.unit))