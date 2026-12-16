"""Fit one physical rigid motion across cameras using multiscale registration of sprite colours."""
import argparse
import json

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation

from night_hull import native,render
from night_review import playback
from night_worker import save,sha,throttle
from refine_actions import Clip,recording
from refine_cabin_review import projection
from refine_cart_palette import setup
from refine_cart_publish import pixels,stage
from refine_source import ASSETS,ROOT,discover,output_folder
from refine_woodwork import CARTS
from rig_gltf import read_glb

ACTIONS=("walk","idle","attack","death")
ROTATION_SCALE=65.
VIEWS=np.arange(32)


def calibration(src,info,folder,unit):
    if (sha(folder/"assembly.glb")!=info["files"]["assembly.glb"]
            or info["geometry"]!=sha(src/"walk.glb")):
        raise ValueError("Check geometry and atlas")
    xyz,faces,uv,_,_=playback(src/"walk.glb")
    kind,f,u,_=setup(src)
    if not np.array_equal(faces,f) or not np.array_equal(uv,u):
        raise ValueError("Incompatible atlas layout")
    with np.load(src/"correction.npz") as pack:scale=float(pack["scale"])
    xyz=xyz/scale
    if len(xyz)!=45 or np.max(np.ptp(xyz[:,kind!=0],axis=0))>.001:
        raise ValueError("Body must be stationary in the reference rig")
    static=np.ascontiguousarray(faces[(kind[faces]!=0).all(1)])
    basis=np.stack([projection(d*11.25,30.) for d in VIEWS])
    cart=CARTS[unit.name]
    # Include the tops of the archer's rear supports at maximum tilt.
    tall=unit.name=="chariot_archer"
    mid=np.array([0.,(cart.front+cart.end)*.5,cart.z+(59. if tall else 22.)])
    pivot=np.array([0.,cart.axle,cart.hub])
    n=244 if tall else 228
    offset=(basis[:,:2]@mid+.5).round().astype(int)-n//2
    lib=native(ROOT)
    lut=np.zeros((256,256,3),np.uint8)
    lut[:,:,0]=np.arange(256,dtype=np.uint8)[None]
    roles=np.ascontiguousarray(np.column_stack([kind*30./255.,np.zeros(len(kind))]),np.float32)
    tex=pixels(*read_glb(folder/"assembly.glb"))
    visible=np.zeros((32,45,n,n),np.uint8)
    masks=[]
    atlas=[]
    depths=[]
    for d,b in enumerate(basis):
        for j in range(45):
            q=xyz[j]@b.T
            q[:,:2]-=offset[d]+.5
            visible[d,j]=render(lib,q,faces,roles,lut,n)[:,:,0]
            if j:continue
            masks.append(render(lib,q,static,roles,lut,n)[:,:,0])
            atlas.append(render(lib,q,static,uv,tex,n))
            z=q[:,2]
            # Long beams can extend past a fixed 255-unit depth window.
            low=b[2]@pivot-127.
            step=1.
            if unit.name=="chariot_archer" or z[kind!=0].min()<low or z[kind!=0].max()>low+255.:
                low=np.floor(z[kind!=0].min())-1.
                step=max(1.,np.ceil(z[kind!=0].max()-low+1.)/255.)
            code=np.ascontiguousarray(np.column_stack([((z-low)/(255.*step)).clip(0.,1.),
                                                       np.zeros(len(q))]),np.float32)
            dr=render(lib,q,static,code,lut,n)
            depths.append(dr[:,:,0].astype(float)*step+low)
    return dict(depth=np.asarray(depths),basis=basis,pivot=pivot,offset=offset,scale=scale,
                prior=(visible>0).sum(1),visible=visible[:,0]>0,rigid=np.asarray(masks),atlas=np.asarray(atlas))


def compare_end(first,last):
    a,x,y=first
    b,u,v=last
    return (x==u and y==v and a.size==b.size and a.tobytes()==b.tobytes())


def extract(unit,catalog,folder,geom):
    clips={}
    sources={}
    n=geom["prior"].shape[1]
    for action in ACTIONS:
        clip=Clip(recording(catalog,unit.name,action),unit)
        if clip.period!=45:raise ValueError("Check chariot timing")
        path=folder/(action+".npy")
        data=np.lib.format.open_memmap(path,mode="w+",shape=(32,45,n,n,4),dtype=np.uint8)
        for d in VIEWS:
            for i in range(45):
                data[d,i]=np.asarray(clip.crop(d,i,geom["offset"][d],(n,n)))
        data.flush()
        sources[action]=clip.manifest()
        sources[action]["crop"]=sha(path)
        clips[action]=data
        print(unit.name,action,clip.row["count"],flush=True)
    still=Clip(recording(catalog,unit.name,"decay"),unit)
    matches=[int(d) for d in VIEWS if compare_end(still.image(d,0),clip.image(d,clip.period-1))]
    sources["decay"]=dict(**still.manifest(),duplicates=matches)
    return clips,sources

def accepted(check):
    # Freeze a broken correspondence at the last good key. Never wrap a one-shot action.
    invalid=np.flatnonzero(check[:,2]<.66)
    return int(invalid[0]) if len(invalid) else len(check)


def track(geom,clips,good=None):
    dep,basis,pivot,offset=[geom[k] for k in ("depth","basis","pivot","offset")]
    ref=clips['walk'][:,0]
    if good is None:
        good=(geom["prior"]>=43)&geom['visible']&(ref[:,:,:,3]>0)&(geom['rigid']>0)
    if good.shape!=dep.shape or good.dtype!=np.bool_:
        raise ValueError("Check registration mask")
    mask=ndi.binary_erosion(good,structure=np.ones((1,3,3)))
    ids=np.array(np.where(mask)).T
    rng=np.random.default_rng(921)
    rng.shuffle(ids)
    test=(ids[:,0]%4)==2
    sets=[ids[~test][:11000],ids[test][:34000]]
    def samples(ids):
        d,y,x=ids.T
        uv=np.stack([x,y],1)
        pos=np.column_stack([uv+offset[d]+.5,dep[d,y,x]])
        pos=(pos[:,None]@basis[d]).squeeze(1)-pivot
        B=basis[d,:2,:]
        j=np.concatenate([B,np.cross(pos[:,None,:],B)/ROTATION_SCALE],axis=2)
        return (d,y,x),uv,pos,B,j
    train=samples(sets[0])
    held=samples(sets[1])
    def project(s,pose):
        _,origin,pts,B,j=s
        r=Rotation.from_rotvec(pose[3:]/ROTATION_SCALE).as_matrix()
        delta=pts@(r-np.eye(3)).T+pose[:3]
        return (origin+(B*delta[:,None]).sum(2))[:,::-1].T
    def grey(frame):
        return frame[:,:,:,:3].astype(np.float32)@[.30,.54,.16]
    def blur(image,sig):
        if sig==0:return image
        return ndi.gaussian_filter(image,(0,sig,sig),truncate=2.5)
    def setup0(sigma):
        img=blur(grey(ref),sigma)
        (d,y,x),_,_,_,j=train
        grad=np.stack([(img[d,y,x+1]-img[d,y,x-1])*.5,(img[d,y+1,x]-img[d,y-1,x])*.5],1)
        mat=(grad[:,:,None]*j).sum(1)
        return img[d,y,x],mat
    sigmas=(3.,1.4,.62,0.)
    pyr={k:setup0(k) for k in sigmas}
    def read(img,sel,xy):
        return ndi.map_coordinates(img,[sel[0][0],*xy],order=1,mode='constant',cval=0.,prefilter=False)
    def solve(frame,start,cold):
        p=start.copy()
        img=grey(frame)
        if cold:levels=[(3.,24,25.),(1.4,16,19.),(.62,14,13.),(0.,8,7.)]
        else:levels=[(.62,9,13.),(0.,7,8.)]
        for sigma,steps,cut in levels:
            src=blur(img,sigma)
            target,j=pyr[sigma]
            for it in range(steps):
                xy=project(train,p)
                diff=target-read(src,train,xy)
                weights=1./(1.+(diff/cut)**2)
                v=j.T*weights
                update=np.linalg.solve(v@j+np.eye(6)*2.,v@diff)
                p+=update*.92
                if np.linalg.norm(update)<.009:break
        return p
    def score(frame,sel,p):
        current=project(sel,p)
        a=ref[sel[0]][:,:3].astype(float)
        b=np.stack([read(frame[:,:,:,k].astype(float),sel,current) for k in range(4)],1)
        error=abs(a-b[:,:3]).mean(1)
        error[b[:,3]<127.]=90.
        return np.array([np.median(error),np.mean(np.minimum(error,90.)),np.mean(error<15.)])
    data={}
    for act in ACTIONS:
        clip=clips[act]
        start=np.zeros(6)
        rows=[]
        for i in range(clip.shape[1]):
            frame=clip[:,i]
            end=solve(frame,start,i==0 or act=="death")
            before=score(frame,held,np.zeros(6))
            check=score(frame,held,end)
            training=score(frame,train,end)
            if not np.isfinite(end).all():raise ValueError("Invalid pose")
            rows.append(np.r_[end,before,check,training])
            start=end.copy()
        rows=np.array(rows)
        # Exclude bad phases on training views alone. Held directions are diagnostic only.
        count=accepted(rows[:,12:15])
        summary=rows[:count,6:12].mean(0).tolist() if count else []
        data[act]=dict(rows=rows.tolist(),accepted=count,diagnostic=summary)
        print(act,count,np.round(summary,3),flush=True)
    return data


def prepare(catalog,edition,output,name):
    folder=output_folder(edition,name)
    dest=output_folder(output,name)
    path=output_folder(catalog,"actions")/"catalog.json"
    records=json.loads(path.read_bytes())
    if records["data"]!=sha(ASSETS.parent/"Data/empires.dat"):raise ValueError("Changed game metadata")
    unit=discover(ASSETS)[name]
    info=json.loads((folder/"colour.json").read_bytes())
    _,src,_=stage(info["previous"],name)
    if dest.exists():raise FileExistsError(dest)
    geom=calibration(src,info,folder,unit)
    dest.mkdir(parents=True)
    np.savez(dest/"cameras.npz",**geom)
    clips,sources=extract(unit,records["files"],dest,geom)
    save(dest/"sources.json",dict(files=sources,catalog=sha(path),edition=edition,
                                  assembly=info["files"]["assembly.glb"],cameras=sha(dest/"cameras.npz")))
    result=track(geom,clips)
    save(dest/"registration.json",dict(sources=sha(dest/"sources.json"),actions=result,
                                      held=VIEWS[VIEWS%4==2].tolist(),rotation_scale=ROTATION_SCALE))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("catalog")
    parser.add_argument("edition")
    parser.add_argument("output")
    parser.add_argument("names",nargs="+",choices=tuple(CARTS))
    args=parser.parse_args()
    throttle(1)
    for name in args.names:prepare(args.catalog,args.edition,args.output,name)