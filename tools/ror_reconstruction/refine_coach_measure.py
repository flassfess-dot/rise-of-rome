"""Cross sections of the free shafts above the fallen cart. Coordinates are x4 sprite pixels."""
import argparse
import numpy as np

from night_worker import save,sha
from refine_action_bundle import checked
from refine_source import ASSETS,output_folder,discover,PixelCentre
from refine_waist_sources import UNITS


def measure(name,points):
    x,y,z=points[:,:3].T.astype(float)
    team=name==UNITS[2]
    profiles=[]
    for u in range(90 if team else 130,200,2):
        section=(abs(x-u)<=1)&(points[:,3]>=31)
        chunks=[]
        for sign in ([0] if team else [-1,1]):
            yc=97+.097*u if team else 87+.18*u if name==UNITS[0] else 121.5
            zc=46.+.034*u+sign*37.
            tile=section&(abs(y-yc)<9.)&(abs(z-zc)<9.)
            if not np.any(tile):continue
            q=np.stack([y[tile],z[tile]],axis=1)
            mean=q.mean(0)
            if np.ptp(q,axis=0).max()>13 or not 62<=len(q)<=275:continue
            chunks.append(dict(y=float(mean[0]),z=float(mean[1]),r=float(np.sqrt(len(q)/(3.*np.pi)))))
        if len(chunks)!=(1 if team else 2):continue
        width=np.linalg.norm(np.subtract(*[[a["y"],a["z"]] for a in chunks])) if not team else 0.
        profiles.append(dict(station=u,width=float(width),centres=chunks))
    if len(profiles)<22:raise ValueError("Check detached carriage orientation")
    return profiles


def prepare(source,dest,unit):
    name=unit.name
    evidence=checked(source,"data.json")
    if evidence["source"]["name"]!=name or 45 not in evidence["phases"]:raise ValueError("Check recording")
    rows=measure(name,np.load(source/"view45.npz")["points"])
    widths=[r["width"] for r in rows]
    print(name,len(rows),min(widths),max(widths),np.median([q['r'] for r in rows for q in r["centres"]]),flush=True)
    dest.mkdir(exist_ok=False,parents=True)
    seq=PixelCentre(unit)
    o=seq.orbit
    basis=np.stack([o.basis(d,30) for d in range(32)])
    offset=np.rint((basis@np.array([0.,-58.,94.]))[:,:2]).astype(int)-np.array([112,84])
    mats=np.concatenate([basis,np.column_stack([-.5-offset,np.zeros(32)])[:,:,None]],axis=2)
    shots=np.empty((32,45,168,224,4),np.uint8)
    for d in range(32):
        x,y=np.int32(np.array(o.anchor)+.5)+offset[d]
        for t in range(45):
            shots[d,t]=np.asarray(seq.frame(d,t).crop((x,y,x+224,y+168)))
    np.save(dest/"sides.npy",shots)
    np.save(dest/"cams.npy",mats)
    save(dest/"data.json",dict(source=sha(source/"data.json"),walk=sha(unit.sheet),sections=rows,
         files={p.name:sha(p) for p in dest.iterdir()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("names",nargs="+",choices=UNITS)
    args=parser.parse_args()
    units=discover(ASSETS)
    for name in args.names:prepare(output_folder(args.input,name),output_folder(args.output,name),units[name])