"""Interpolate the same surface point on all 45 poses, including the atlas gutter."""
import argparse
import numpy as np
from scipy import ndimage as ndi

from refine_cart_views import Kernels,light
from refine_color import projected_samples
from refine_phase_colour import estimate,balance
from night_worker import save,sha
from refine_actor_stage import Stage
from refine_source import ASSETS,discover,output_folder,PixelCentre
from refine_action_bundle import checked


def barycentric(uv,faces,size):
    # Build small bounding boxes, assign each texel to the triangle with
    # the largest minimum signed coordinate. Indices may be split by UV seams.
    q=uv[faces].astype(float)*(size-1)
    lo=np.floor(q.min(1)).astype(int)
    hi=np.ceil(q.max(1)).astype(int)
    if lo.min()<0 or hi.max()>=size:raise ValueError("Check texture wrap")
    stride=1+hi-lo
    n=stride[:,0]*stride[:,1]
    if n.sum()>40000000:raise ValueError("Check UV packing")
    i=np.repeat(np.arange(len(n)),n)
    delta=np.arange(len(i))-np.repeat(np.cumsum(n)-n,n)
    x=lo[i,0]+delta%stride[i,0]
    y=lo[i,1]+delta//stride[i,0]
    base=q[:,0]
    a=q[:,1]-base
    b=q[:,2]-base
    cross=lambda p,q:p[:,0]*q[:,1]-p[:,1]*q[:,0]
    area=cross(a,b)
    skip=abs(area)<1.e-10
    area[skip]=1.
    off=np.column_stack([x,y])-base[i]
    u=cross(off,b[i])/area[i]
    v=cross(a[i],off)/area[i]
    w=1.-u-v
    weight=np.minimum(np.minimum(u,v),w)
    keep=(weight>=-1.e-6)&~skip[i]
    seq=np.flatnonzero(keep)
    order=seq[np.argsort(-weight[keep],kind="stable")]
    _,j=np.unique(y[order]*size+x[order],return_index=True)
    t=order[j]
    pixel=np.full((size,size),-1,np.int32)
    pixel[y[t],x[t]]=np.arange(len(t))
    d,idx=ndi.distance_transform_edt(pixel<0,return_indices=True)
    hit=np.nonzero(d<=1.55)
    source=pixel[tuple(idx[:,hit[0],hit[1]])]
    pick=t[source]
    corners=faces[i[pick]]
    bary=np.column_stack([w[pick],u[pick],v[pick]])
    return hit,corners,bary,d[hit]


def interpolate(vertices,corners,bary):
    return np.einsum("ijk,ij->ik",vertices[corners],bary)



def sample(image,uv):
    u,v=uv.T
    result=[ndi.map_coordinates(channel,[v,u],order=1,mode="constant",cval=0) for channel in image.transpose(2,0,1)]
    return np.column_stack(result)


def collect(model,out):
    info=checked(model,"actors.json")
    rig=output_folder(info["rig"],model.name)
    stage=Stage(rig,model)
    ids,tri,uv,image=stage.actors["horse"]
    seq=PixelCentre(discover(ASSETS)["scythed_chariot"])
    if stage.seq.period!=45 or seq.period!=45:raise ValueError("Check pose registration")
    pix,corners,bary,dist=barycentric(uv,tri,len(image))
    world=ids[corners]
    xyz=interpolate(stage.positions[0],world,bary)
    x,y,z=xyz.T
    region=(y>=-142.)&(y<6.)&(z>=54.)&(z<140.)&(abs(x)>3.)
    world,bary,dist=world[region],bary[region],dist[region]
    pix=tuple(x[region] for x in pix)
    print(model.name,len(x),len(world),flush=True)
    loc=np.asarray([interpolate(p,world,bary) for p in stage.positions],np.float32)
    signs=np.where(loc[0,:,0]>=0,1,-1)
    # D16 and D00 see the two outer flanks. Additional views look
    # towards the hip and expose the last few cm near the rear shaft end.
    q=loc.copy()
    q[:,:,0]+=48.*signs
    refs=[]
    for angles in ((16,0),(20,28),(14,2)):
        colours=np.zeros((*q.shape[:2],4),np.uint8)
        for d,sign in zip(angles,(1,-1)):
            take=signs==sign
            basis=seq.orbit.basis(d,30)
            points=q[:,take]@basis[:2].T+seq.orbit.anchor
            for t,where in enumerate(points):
                colours[t,take]=sample(np.asarray(seq.frame(d,t)),where)
        refs.append(colours)
    out.mkdir(exist_ok=False,parents=True)
    np.savez(out/"mapping.npz",y=pix[0],x=pix[1],loc=loc,dist=dist,refs=np.asarray(refs),base=image[pix])
    save(out/"registration.json",dict(source=sha(model/"actors.json"),donor=sha(seq.unit.sheet),
             counts=len(world),files={"mapping.npz":sha(out/"mapping.npz")}))
    print("mapped",model.name,flush=True)


def ramp(value):
    v=np.clip(value,0.,1.)
    return v*v*(3.-2.*v)


def corridor(name,xyz):
    x,y,z=xyz.T
    if name=="chariot_archer":
        pole=70.-.39*y
        side=ramp((np.abs(x)-11.)/10.)
        back=ramp((-y-22.)/18.)
    else:
        pole=np.interp(y,[-128,-110,-90,-70,-50,-30,-16,-7],[116.,109.,102.,99.,97.4,97.,99.,102.])
        side=ramp((np.abs(x)-5.)/12.)
        back=ramp((-y+2.)/11.)
    front=ramp((y+118.)/12.)
    weight=ramp((19.-np.abs(z-pole+3.))/9.)
    return side*front*back*weight


def classify(rgb):
    r,g,b=rgb.astype(float).transpose(2,0,1)
    blue=(b>r*1.65+9.)&(b>1.55*g+7.)
    warm=(r>b+8.)&(g>b-3.)&(r<g*2.1+20)
    return blue,warm


def patch(name,pix,loc,refs,base):
    area=corridor(name,loc[0])
    region=np.flatnonzero(area>.001)
    where=tuple(i[region] for i in pix)
    prev=base[region].astype(float)
    x,y,z=loc[0,region].T
    top=refs[0][:,region,:]
    front=refs[2][:,region,:]
    rear=refs[1][:,region,:]
    sides=np.concatenate([top,front],0)
    blue,_=classify(sides[:,:,:3])
    blue&=sides[:,:,3]>250
    strength=blue.mean(0)
    edge=ramp((strength-.30)/.45)
    fabric=ramp((y+114.)/10.)*ramp((-y-52.)/8.)
    textile=fabric*edge
    shade=np.sum(sides[:,:,:3]*blue[:,:,None],0)/blue.sum(0).clip(1)[:,None]
    shade+=.78*np.clip(top[0,:,:3].astype(float)-shade,-18.,18.)*blue[0,:,None]
    flank=np.concatenate([top,rear],0)
    _,warm=classify(flank[:,:,:3])
    warm&=(flank[:,:,3]>250)&(flank[:,:,0]>24)
    coat=np.sum(flank[:,:,:3]*warm[:,:,None],0)/warm.sum(0).clip(1)[:,None]
    hair=ramp((y+72.)/11.)*(1.-textile)
    behind=ramp((y+35.)/15.)
    local=np.column_stack([60*np.sign(x),y,z])
    donor=(y>-53.)&(y<-27.)&(warm.mean(0)>.7)&(np.abs(x)>19.)
    if donor.sum()<20:raise ValueError("Check exposed rump")
    from scipy.spatial import cKDTree
    idx=cKDTree(local[donor]).query(local,k=16)[1]
    near=np.median(coat[donor][idx],axis=1)
    conf=ramp((warm.mean(0)-.12)/.5)*(1.-.86*behind)
    hide=near*(1.-.44*behind[:,None])
    fur=hide+(coat-hide)*conf[:,None]
    target=prev+(shade-prev)*textile[:,None]+(fur-prev)*hair[:,None]
    scale=area[region,None]
    colour=np.clip(np.rint(prev+(target-prev)*scale),0,255).astype(np.uint8)
    return where,colour,area[region],textile,hair


def fit(rig,model,mapped,dest):
    rec=checked(rig,"result.json")
    src=output_folder(rec["parent"],rig.name)
    prior=checked(model,"actors.json")
    sample=checked(mapped,"registration.json")
    if (prior["source"]!=rec["source"] or rec["source"]!=sha(src/"result.json") or
            sample["source"]!=sha(model/"actors.json")):raise ValueError("Check registration")
    stage=Stage(src,model)
    ids,tri,uv,image=stage.actors["horse"]
    with np.load(rig/"correction.npz") as p:q=p["points"]
    with np.load(mapped/"mapping.npz") as data:
        pix=(data["y"],data["x"])
        loc=data["loc"]
        if not np.array_equal(data["base"],image[pix]):raise ValueError("Atlas changed")
        where,colours,weight,cloth,hair=patch(rig.name,pix,loc,data["refs"],data["base"])
    # Full depth buffer with unassigned UVs for other actors.
    coords=np.full(stage.uv.shape,-1.,np.float32)
    coords[:len(ids)]=uv
    seq=stage.seq
    pts=q[:,stage.ids]*seq.orbit.meters_per_pixel
    rays,_,links=projected_samples(seq,30,pts,stage.tri[7],coords,image,45,80000000,temporal=True)
    k=Kernels()
    clean=image.copy()
    clean[where]=colours
    before=estimate(k,rays,links,image)
    solo=estimate(k,rays,links,clean)
    print(rig.name,"current",before,"clean only",solo,flush=True)
    # Optimize contact shadow only where parts of the horse can be seen with
    # a cart. Preserve the rest of the horse, including the registered spots.
    x,y,z=loc[0].T
    belt=(abs(x)>3.)&(y>-142.)&(y<6.)&(z>54.)&(z<140.)
    allow=np.zeros(image.shape[:2],bool)
    allow[tuple(v[belt] for v in pix)]=True
    contact=clean
    for _ in range(2):
        contact=balance(k,rays,links,contact,contact,allow,.18,60,85)
        print("fit",estimate(k,rays,links,contact),flush=True)
    shared=contact.copy()
    shared[where]=colours
    print("shared",estimate(k,rays,links,shared),flush=True)
    dest.mkdir(exist_ok=False,parents=True)
    np.savez(dest/"maps.npz",clean=clean,contact=contact,shared=shared,pixel_y=where[0],pixel_x=where[1],
             weight=weight,cloth=cloth,hair=hair)
    # Compare blends of observed shadow with the unobstructed fabric.
    options=[]
    for amount in (0.,.25,.5,.75,.9,1.):
        test=contact.copy()
        mix=(amount*weight)[:,None]
        test[where]=np.rint((1.-mix)*contact[where]+mix*colours)
        result=estimate(k,rays,links,test)
        options.append(result)
        print("open",amount,result,flush=True)
    save(dest/"maps.json",dict(source=sha(model/"actors.json"),rig=sha(rig/"result.json"),rays=len(rays),
         registration=sha(mapped/"registration.json"),before=before,solo=solo,options=options,
         files={"maps.npz":sha(dest/"maps.npz")}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("rig")
    parser.add_argument("model")
    parser.add_argument("mapped")
    parser.add_argument("dest")
    parser.add_argument("names",nargs="+",choices=["chariot","chariot_archer"])
    parser.add_argument("--collect",action="store_true")
    args=parser.parse_args()
    light()
    for name in args.names:
        rig,model,mapped,dest=[output_folder(label,name) for label in (args.rig,args.model,args.mapped,args.dest)]
        if args.collect:collect(model,mapped)
        fit(rig,model,mapped,dest)