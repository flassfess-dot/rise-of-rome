"""Align independent actions, compare their evidence with a walk-only pass, protect hidden wood."""
import argparse
import json

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation

from night_review import playback
from night_worker import save,sha
from refine_action_track import ACTIONS,ROTATION_SCALE
from refine_cart_palette import setup,chart,predict
from refine_cart_publish import pixels,stage
from refine_cart_views import Kernels,light
from refine_contours import gpu
from refine_detach_review import checked
from refine_grain import regularise
from refine_source import output_folder
from refine_woodwork import CARTS
from rig_gltf import read_glb


def read(path):
    return json.loads(path.read_bytes())


def load_case(folder):
    record=read(folder/"registration.json")
    sources=read(folder/"sources.json")
    ref=output_folder(sources["edition"],folder.name)
    split=checked(ref)
    if (record["sources"]!=sha(folder/"sources.json") or sources["cameras"]!=sha(folder/"cameras.npz")
            or sources["assembly"]!=split["assembly"] or record["rotation_scale"]!=ROTATION_SCALE):
        raise ValueError("Check registration input")
    cameras=dict(np.load(folder/"cameras.npz"))
    clips={}
    poses={}
    for key in ACTIONS:
        path=folder/(key+".npy")
        if sha(path)!=sources["files"][key]["crop"]:raise ValueError("Changed source clip")
        clips[key]=np.load(path,mmap_mode="r")
        pose=record["actions"][key]
        stop=pose["accepted"]
        if stop<2 or (key!="death" and stop!=45):raise ValueError(f"Unreliable {key} motion, {stop} keys")
        poses[key]=np.asarray(pose["rows"])[:stop,:6]
    center=poses["walk"].mean(0)
    return ref,cameras,clips,{key:p-center for key,p in poses.items()}


def location(src,geom,k):
    import torch
    xyz,faces,uv,tex,_=playback(src/"walk.glb")
    kind,_,_,_=setup(src)
    basis,offset=geom["basis"],geom["offset"]
    size=len(tex)
    start=(int((uv[kind>0]*float(size-1)).min())//128)*128
    side=size-start
    pts=gpu(xyz[0]/float(geom["scale"]))
    fixed=gpu(faces[(kind[faces]!=0).all(1)],torch.int32)
    local=gpu((uv*(size-1)-start)/(side-1))
    cam=gpu(np.stack([np.column_stack([basis[d],[*(-offset[d]-.5),0]]) for d in range(32)]))
    n,s=xyz.shape[1],geom["prior"].shape[1]
    pix=torch.empty((1,32,n,3),device='cuda')
    depth=torch.zeros((1,32,s,s),device='cuda',dtype=torch.int32)
    coords=torch.full((32,s,s,2),-1.,device='cuda')
    k.call("project",n,32,1,pts,cam,pix,n)
    k.call("depth",len(fixed),32,1,pix,fixed,depth,n,len(fixed),s)
    k.call("atlas_coords",len(fixed),32,1,pix,fixed,depth,local,coords,n,len(fixed),s)
    return coords.cpu().numpy(),chart(kind,faces,uv,size,start),start


def observe(geom,clips,poses):
    dep,basis,pivot,offset,prior,rigid=[geom[k] for k in ("depth","basis","pivot","offset","prior","rigid")]
    def samples(clip,ps,d,pts):
        r=Rotation.from_rotvec(ps[:,3:]/ROTATION_SCALE).as_matrix()
        loc=((pts@r.transpose(0,2,1)+ps[:,None,:3]+pivot)@basis[d,:2].T)-offset[d]-.5
        i,j=loc.transpose(2,0,1)
        f=np.broadcast_to(np.arange(len(r))[:,None],i.shape)
        coords=np.stack([f,j,i])
        sampled=np.stack([ndi.map_coordinates(clip[d,:len(r),:,:,q],coords,order=1,prefilter=False)
                          for q in range(4)],2)
        mid=np.partition(sampled,len(r)//2,axis=0)[len(r)//2].astype(float)
        err=abs(sampled[:,:,:3]-mid[None,:,:3]).mean(2)
        confidence=((err<14.)&(sampled[:,:,3]>244)).mean(0)
        return mid[:,:3],confidence
    items=[]
    for d in range(32):
        y,x=np.where(ndi.binary_erosion(rigid[d]>0))
        pts=np.column_stack([x+offset[d,0]+.5,y+offset[d,1]+.5,dep[d,y,x]])@basis[d]-pivot
        cols=[np.column_stack([np.full(len(y),d),y,x,prior[d,y,x],rigid[d,y,x],geom["atlas"][d,y,x,:3]])]
        for act in ACTIONS:
            colour,conf=samples(clips[act],poses[act],d,pts)
            cols.append(np.column_stack([colour,conf]))
        items.append(np.hstack(cols))
    return np.vstack(items)


def observations(data,loc):
    # A ray is a single projected material location. Repeated frames do not create extra votes.
    d,_,_,seen,_=data[:,:5].astype(int).T
    old=data[:,5:8]
    colors=data[:,8:].reshape(len(data),4,4)
    wal,idle,attack,death=colors[:,:,:3].transpose(1,0,2)
    cw,ci,ca,cd=colors[:,:,3].T
    def mae(a,b):return abs(a-b).mean(1)
    w=(seen>=40)&(cw>.48)&(loc[:,0]>=0)
    confidence=(ca>.57)&(cd>.55)&(mae(attack,death)<12.)
    extra=confidence&(mae(attack,wal)>26.)&(mae(old,attack)+8.<mae(old,wal))&(mae(old,attack)<30.)
    candidate=(seen==0)&extra&(loc[:,0]>=0)
    correct=seen>8
    colour=colors[:,:,:3]
    aff=colors[:,:,3]
    # Give a different pose as much weight as a repeated one.
    a=1./(1.+(np.abs(colour-old[:,None]).mean(2)/32.)**2)
    weights=a*(aff**2)
    weights[:,0]*=np.clip(seen/24.,0,1.)
    weights[extra,0]*=.02
    seed=np.sum(weights[:,:,None]*colour,axis=1)/np.maximum(.00001,weights.sum(1,keepdims=True))
    weights/=1.+(np.abs(colour-seed[:,None,:]).mean(2)/19.)**2
    mix=(weights[:,:,None]*colour).sum(1)/np.maximum(.00001,weights.sum(1,keepdims=True))
    support=weights.sum(1)
    confident=correct&((cw>.4)|(support>1.3))
    use=(confident|candidate|extra)&(loc[:,0]>=0)
    weight=np.clip(.14+.42*support,0.,1.4)*np.where(extra,1.15,1.)
    common=np.column_stack([loc,mix,weight,d])
    single=np.column_stack([loc,wal,cw,d])
    return single,w,common,use,candidate


def evidence(loc,seen,extra,codes):
    # A new direction need not imply a new texel. Count both, distinguishing bilinear neighbours.
    n=len(codes)
    lo=np.floor(loc*(n-1)).astype(int).clip(0,n-2)
    near=np.rint(loc*(n-1)).astype(int).clip(0,n-1)
    valid=loc[:,0]>=0
    used=np.zeros_like(codes,bool)
    px,py=lo[(seen>0)&valid].T
    for a,b in [(0,0),(1,0),(0,1),(1,1)]:used[py+b,px+a]=True
    x,y=near[extra&valid].T
    vote=np.zeros_like(codes,int)
    np.add.at(vote,(y,x),1)
    keys=(vote>0)&(codes>1)
    return dict(rays=int(len(x)),distinct=int(keys.sum()),uncovered=int((keys&~used).sum()),
                multiple=int((keys&~used&(vote>1)).sum()))


def fit(tile,codes,rays):
    # Bounded updates only. Keep the reconstructed deck where the actor cast a shadow.
    raw=regularise(tile,rays,codes,.10,.12,.10)
    delta=raw.astype(int)-tile
    out=tile.copy()
    ok=codes>1
    out[ok]=tile[ok]+np.clip(delta[ok],-15,15)
    return out


def fuse(name,edition,k):
    folder=output_folder(edition,name)
    meta=folder/"fusion.json"
    if meta.exists():raise FileExistsError(meta)
    ref,geom,clips,poses=load_case(folder)
    _,src,_=stage(read(ref/"colour.json")["previous"],name)
    atlas=pixels(*read_glb(ref/"cart.glb"))
    uv,codes,start=location(src,geom,k)
    tile=atlas[start:,start:]
    data=observe(geom,clips,poses)
    d,y,x,seen,_=data[:,:5].astype(int).T
    loc=uv[d,y,x]
    old=pixels(*read_glb(ref/"assembly.glb"))[start:,start:]
    valid=(loc[:,0]>=0)&(np.max(abs(predict(old,loc)-data[:,5:8]),1)<=1.)
    if valid.mean()<.995:raise ValueError("Check projection against exported texture")
    data,loc,d,seen=[v[valid] for v in (data,loc,d,seen)]
    alone,plain,multi,mixed,extra=observations(data,loc)
    held=(d%4)==2
    colors=data[:,8:].reshape(len(data),4,4)[:,:,:3]
    target=(seen==45)&held
    def measure(texture):
        values=predict(texture,loc[target])
        return np.abs(values[:,None,:]-colors[target]).mean((0,2)).tolist()
    walk=fit(tile,codes,alone[plain&~held])
    all_actions=fit(tile,codes,multi[mixed&~held])
    before,single,proposed=map(measure,[tile,walk,all_actions])
    # Publish an experimental atlas only if it improves on both controls.
    use=np.mean(proposed)<min(np.mean(before),np.mean(single))
    result=all_actions if use else tile
    path=folder/"texture.npz"
    np.savez(path,result=result,walk=walk,proposed=all_actions,start=start,
             sites=data[extra,:5].astype(int),colours=data[extra,5:],locations=loc[extra])
    stats=dict(edition=edition,unit=name,registration=sha(folder/"registration.json"),
               split=sha(ref/"cart.glb"),file=sha(path),held=int(target.sum()),
               excluded=int((~valid).sum()),old=before,walk=single,multi=proposed,
               applied=bool(use),changed=int(np.any(result!=tile,axis=2).sum()),
               extra=evidence(loc,seen,extra,codes),
               training=evidence(loc,seen,extra&~held,codes))
    save(meta,stats)
    print(name,stats["extra"],stats["training"],"applied",use,"held",stats["held"],
          "mean",np.round(np.mean([before,single,proposed],1),4),np.round(proposed,3),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("edition")
    parser.add_argument("names",nargs="+",choices=tuple(CARTS))
    args=parser.parse_args()
    light()
    kernels=Kernels()
    for name in args.names:fuse(name,args.edition,kernels)