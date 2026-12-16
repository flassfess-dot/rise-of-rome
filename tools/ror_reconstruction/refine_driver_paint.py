"""Sample a separately tagged standing figure through the full visibility buffer."""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from refine_cart_palette import observations,chart
from refine_woodwork import CARTS


def figure(src,seq,k,track):
    _,faces,uv,tex,_=track
    with np.load(src/"standing.npz") as parts,np.load(src/"correction.npz") as pack:
        driver=parts["roles"]=="Driver"
        scale=float(pack["scale"])
        v=pack["base"]
        poses=pack["points"]
    from rig_gltf import read_mesh
    pos,norm,f,coords,_=read_mesh(src/"walk.glb")
    diff,weld=cKDTree(v).query(pos/scale)
    if diff.max()>.0004 or not np.array_equal(faces,f) or not np.array_equal(coords,uv):
        raise ValueError("Check driver chart weld")
    if np.ptp(driver[weld][f].astype(int),axis=1).any():
        raise ValueError("Shared actor faces")
    stable=np.max(np.abs(poses-v),axis=(0,2))<.0004
    x,y,z=v.T
    mask=driver&(np.abs(x+5.)<35.)&(z<132.)&(y>(11. if src.name=="chariot_archer" else 23.))
    if not mask.any() or not np.all(stable[mask]):raise ValueError("Lower body moves off the deck")
    label=mask[weld].astype(np.int32)*2
    rays,start=observations(seq,k,track,(label,f,uv,tex))
    return v[weld],norm,faces,uv,tex,label,start,rays


def surface(v,n,f,u,t,label,start):
    from refine_lining import transfer
    fixed=label>0
    size=len(t)-start
    region=(u*(len(t)-1)-start)
    # Other charts in the tile must not even sample the margin with bilinear filtering.
    use=(region[f].max(1)>=-1.).all(1)
    block=f[use]
    all_fixed=fixed[block].all(1)
    # Handle a border between two pieces of the garment without changing another surface.
    mask,params,guard=transfer(size,region,block,np.column_stack([v,n]),all_fixed)
    paint=chart(label,f,u,len(t),start)
    good=(paint[mask]==2)&(params[:,2]<129.)
    if np.mean(good)<.85:raise ValueError("Check extent of lower body")
    inside=mask.copy()
    inside[mask]=good
    dist,ids=ndi.distance_transform_edt(~inside,return_indices=True)
    margin=(dist>0)&(dist<2.1)&(paint==2)&~guard
    return inside,params[good],margin,tuple(ids[:,margin])


def groups(pos,name):
    z=pos[:,2]
    high=name!="chariot_archer"
    pair=name=="scythed_chariot"
    h=z+(4.6 if pair else (4. if high else 0.))
    boot=h<(74. if pair else (73. if high else 71.4))
    if pair:boot|=np.abs(h-79.6)<1.25
    skin=~boot&(h<(100. if high else 95.))
    low=~boot&~skin
    return np.select([boot,skin,low],[1,2,3],0),h


def basecolour(pos,name,old):
    from refine_stance_paint import shades
    from refine_stance import ease
    x,y,z,_,_,nz=pos.T
    light=np.clip((pos[:,3:]@[-.61,.16,.78]),-1.,1.)
    high=name!="chariot_archer"
    pair=name=="scythed_chariot"
    label,h=groups(pos,name)
    cloth=label==3
    grids=(None,None,np.ones(len(x),bool),x,y,z,light,nz)
    raw=shades(grids,old,np.zeros(len(x)),old,[],name).astype(float)
    warm=np.clip(.76+.28*light,.4,1.08)
    knee=np.interp(h,[71.,80.,86.,93.,100.],[.86,1.,.86,.42,.29])
    bright=ease((y-(60. if high else 43.))/13.)
    leg=(warm*knee*(.53+.47*bright))[:,None]*[181.,133.,104.]
    if not high:leg*=.94
    raw[label==2]=leg[label==2]
    off=y-(26. if pair else 22. if high else 0.)
    hem=h-(102.9+.067*(x+5.)+.13*(off-55.)+(1.4 if high else 0.))
    band=1.-.52*np.exp(-(hem/1.04)**2)
    if pair:band=1.-.43*np.exp(-((h-100.)/1.12)**2)
    shade=(.74-.009*x+.19*light).clip(.38,1.1)
    fold=.14*np.exp(-((x+4.+.31*(h-108.))/2.1)**2)
    weave=1.+.021*np.sin(off*.62+.1*h)+.023*np.cos(1.03*x-.06*h)
    tone=band*weave*np.clip(.9+.52*nz,.4,1.)*(shade-fold)
    raw[cloth]=(tone[:,None]*[176.,158.,135.])[cloth]
    return raw.clip(0.,255.)


def renew(tile,details,rays,name):
    from refine_stance import ease
    inside,pos,margin,owners=details
    old=tile[inside].astype(float)
    kind,h=groups(pos,name)
    prior=basecolour(pos,name,old)
    xy=rays[:,:2]*(len(tile)-1)
    x,y=np.rint(xy).astype(int).T
    support=np.zeros(inside.shape)
    np.add.at(support,(y,x),rays[:,5])
    weight=ndi.gaussian_filter(support,.86)[inside]
    lit=old.mean(1)
    u=prior.mean(1)
    samples=np.column_stack([pos[:,:3]*[1.,1.,1.24],pos[:,3:]*1.3,25.*kind])
    dist,idx=cKDTree(samples).query(samples,k=36)
    kernel=np.exp(-.5*(dist/1.55)**2)
    confident=np.clip(weight/.60,.05,1.)
    gate=np.clip((u*.65+25.)/(abs(lit-u)+.1),0.,1.)
    w=kernel*(.16+.84*gate[idx])*confident[idx]
    def local(value,weights):
        return np.sum(weights[:,:,None]*value[idx],1)/np.maximum(.00001,weights.sum(1,keepdims=True))
    center=local(old,w)
    dev=np.linalg.norm(old-center,axis=1)
    w*=1./(1.+(dev[idx]/39.)**2)
    center=local(old,w)
    support=confident*local(confident[:,None],kernel)[:,0]
    keep=ease((support-.013)/.94)
    mix=np.where(kind==3,.45,.28)
    supported=(.19+mix*keep)[:,None]
    target=prior+supported*(center-prior)
    residual=(old-center).clip(-12.,12.)
    target+=.25*residual
    fade=ease((129.-h)/5.)
    result=tile.copy()
    result[inside]=np.rint(old+fade[:,None]*(target-old)).clip(0,255).astype(np.uint8)
    result[margin]=result[owners]
    return result,weight


def balance(base,fit,details,name,weight):
    from refine_stance import ease
    inside,pos,margin,owners=details
    kinds,h=groups(pos,name)
    cloth=kinds==3
    skin=kinds==2
    shoes=kinds==1
    # Preserve fabric folds but cap the effect of sharp occlusion boundaries.
    amount=np.select([shoes,skin,cloth],[1.14,1.10,1.0])
    prior=base[inside].astype(float)
    obs=fit[inside].astype(float)
    lum=obs.mean(1)
    strength=np.clip(weight/.72,.02,1.)
    features=np.column_stack([pos[:,:3]*[1.,1.,1.22],pos[:,3:]*1.4,25.*kinds])
    d,idx=cKDTree(features).query(features,k=30)
    targets=np.array([[1.,1.,1.],[1.44,.95,.61],[1.31,.96,.73],[1.10,1.015,.885]])[kinds]
    tint=np.clip((obs-lum[:,None]*targets),-8.,8.)
    # Isolate lining and equipment mistakenly projected onto skin and boots.
    wrong=(obs[:,2]-obs[:,0]>5.)|(np.max(np.abs(obs-lum[:,None]*targets),axis=1)>32.)
    reliability=strength*np.where(wrong,.04,1.)
    w=np.exp(-.5*(d/1.82)**2)*reliability[idx]
    def average(values,weights):
        return (values[idx]*weights).sum(1)/np.maximum(.001,weights.sum(1))
    mean=average(lum,w)
    dev=np.abs(lum-mean)
    cutoff=np.select([shoes,skin,cloth],[16.,23.,31.])
    w=w/np.sqrt(1.+(dev[idx]/cutoff[idx])**2)
    mid=average(lum,w)
    detail=np.clip(lum-mid,-cutoff,cutoff)
    good=ease((strength-.01)/.71)
    lo=prior.mean(1)
    high=np.select([shoes,skin,cloth],[18.,32.,41.])
    smooth=lo+np.clip(mid-lo,-high,high)*np.where(cloth,.91,.86)*ease(average(strength,w)/.7)
    spec=np.array([0.,.70,.57,1.])[kinds]
    observed=mid+detail*(.19+amount*.53)*spec
    limit=high*(.65+amount*.76)
    window=np.clip(observed-smooth,-limit,limit)
    brightness=smooth+window*(.26+.66*amount)*good
    # Keep narrow shadows on the legs from becoming dark patches of upholstery.
    limit=np.where(skin,.63,.36)*lo
    floor=np.where(skin,17.,10.)
    brightness=np.maximum(brightness,np.maximum(floor,limit))
    result=brightness[:,None]*targets + (.15+amount*.5)[:,None]*tint*good[:,None]
    threshold=ease((127.-h)/4.)
    output=base.copy()
    output[inside]=np.rint(prior+(result-prior)*threshold[:,None]).clip(0,255).astype(np.uint8)
    output[margin]=output[owners]
    return output


def correct(tile,details,rays,name):
    from refine_grain import regularise
    inside,pos,margin,owners=details
    base,weight=renew(tile,details,rays,name)
    codes=np.zeros(inside.shape,int)
    codes[inside]=groups(pos,name)[0]
    codes[margin]=codes[owners]
    # The TV solver has a special highlight term for rail group 3.
    # Use plain labels (1, 2 and 5) here so there are no edges between materials.
    labels=np.array([0,1,2,5])[codes]
    fitted=regularise(base,rays,labels,.025,.008,.025)
    return balance(base,fitted,details,name,weight),codes


def errors(tile,candidate,rays,codes):
    from refine_cart_palette import predict
    x,y=np.rint(rays[:,:2]*(len(tile)-1)).astype(int).T
    role=codes[y,x]
    diff=np.column_stack([np.abs(predict(img,rays)-rays[:,2:5]).mean(1) for img in (tile,candidate)])
    report={}
    for i,group in enumerate(("all","footwear","skin","cloth")):
        sel=role==i if i else np.ones(len(role),bool)
        if not sel.any():raise ValueError("No samples for "+group)
        report[group]=np.average(diff[sel],axis=0,weights=rays[sel,5]).tolist()
    return report


def dress(src,seq,k,track,atlas,allowed,held):
    if src.name not in CARTS:raise ValueError("Expected a chariot")
    v,n,f,u,tex,label,start,rays=figure(src,seq,k,track)
    details=surface(v,n,f,u,tex,label,start)
    tile=atlas[start:,start:]
    train=~np.isin(rays[:,6].astype(int),held)
    cv,codes=correct(tile,details,rays[train],src.name)
    partial=errors(tile,cv,rays[~train],codes)
    result,codes=correct(tile,details,rays,src.name)
    full=errors(tile,result,rays,codes)
    target=allowed[start:,start:]
    if (target[codes>0].any() or np.any(result[codes==0]!=tile[codes==0])
            or full["all"][0]<=full["all"][1]):
        raise ValueError("Check isolated driver chart and visibility")
    target[codes>0]=True
    after=atlas.copy()
    after[start:,start:]=result
    metrics=dict(held=partial,fit=full,start=start,groups=len(rays),
                 samples=int(np.rint(rays[:,5].astype(float).sum()*seq.period)),
                 changed=int(np.any(tile!=result,axis=2).sum()))
    print(src.name,"driver",metrics,flush=True)
    return after,metrics