"""Parametrise the inner face of a painted cart without crossing the lip of the shell."""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from refine_woodwork import CARTS,shell
from rig_gltf import TO_GLTF,accessor


def strips(positions,xyz,faces,template):
    """Use the construction rings to identify sides after UV vertices have been split."""
    err,idx=cKDTree(positions).query(xyz)
    k=len(positions)//71
    half=k//2
    if (k not in (16,26) or len(positions)!=len(template.vertices) or err.max()>.0004 or
            len(np.unique(idx))!=len(positions) or not np.array_equal(
                np.sort(idx[faces],axis=1),np.sort(template.faces,axis=1))):
        raise ValueError("Check shell topology")
    height=np.array([0.,.024,.068,.093,*([.18,.34,.50,.66,.82] if half==13 else []),.907,.94,.976,1.])
    top=np.r_[height,height[::-1]][idx%k]
    inside=((idx[faces]%k)>=half).all(1)&(np.ptp(idx[faces]//k,1)>0)
    if inside.sum()!=140*(half-1):raise ValueError("Incomplete lining")
    return np.column_stack([idx//k,top]),inside


def transfer(size,uv,faces,param,inside):
    """Interpolate surface attributes on selected triangles. Protect shared texels."""
    out=np.full((size,size,param.shape[1]),np.nan)
    guard=np.zeros((size,size),bool)
    for tri,ok in zip(faces,inside,strict=True):
        a,b,d=uv[tri].astype(float)
        basis=np.array([b-a,d-a])
        if abs(np.linalg.det(basis))<1.e-7:raise ValueError("Collapsed chart UV")
        x0,y0=np.maximum(0,np.floor(uv[tri].min(0)).astype(int))
        x1,y1=np.minimum(size-1,np.ceil(uv[tri].max(0)).astype(int))
        yy,xx=np.mgrid[y0:y1+1,x0:x1+1]
        q=np.column_stack([xx.ravel(),yy.ravel()])
        inv=np.linalg.inv(basis)
        m=(q-a)@inv
        weights=np.column_stack([1.-m.sum(1),m])
        # At a UV boundary bilinear filtering may sample a texel just outside the face.
        grad=np.column_stack([-inv.sum(1),inv])
        reach=0. if ok else np.abs(grad).sum(0)
        use=(weights+reach).min(1)>-1.e-6
        pixels=tuple(q[use,::-1].T)
        if ok:out[pixels]=weights[use]@param[tri]
        else:guard[pixels]=True
    good=np.isfinite(out[:,:,0])&~guard
    if not good.any():raise ValueError("No protected surface in atlas")
    return good,out[good],guard


def coordinates(src,scene,data,side,start):
    mesh,=[m for m in scene["meshes"] if m["name"]=="Painted box"]
    part,=mesh["primitives"]
    a=part["attributes"]
    with np.load(src/"standing.npz") as parts,np.load(src/"correction.npz") as pack:
        v=pack['base'][parts['roles']=='Body']
        scale=float(pack["scale"])
    xyz=(accessor(scene,data,a["POSITION"])@TO_GLTF)/scale
    uv=accessor(scene,data,a["TEXCOORD_0"])*(side-1)-start
    faces=accessor(scene,data,part["indices"]).reshape(-1,3)
    param,inside=strips(v,xyz,faces,shell(CARTS[src.name]))
    return transfer(side-start,uv,faces,param,inside)


def ease(x):
    t=np.clip(x,0.,1.)
    return t*t*(3.-2.*t)


def restore(colour,sz,name):
    """Extend painted bands through the occluded nose using the same shell on both sides."""
    s,z=sz.T
    if (len(sz)!=len(colour) or not np.isfinite(sz).all() or
            min(s.min(),z.min())<-.00001 or z.max()>1.00001 or s.max()>70.00001):
        raise ValueError("Check lining coordinates")
    arc=np.abs(s-35.)
    p=np.column_stack([z*144.,s*8.])
    cells=tuple(np.rint(p).astype(int).T)
    y=colour.astype(float)
    def field(weight,sigma,tone=y):
        accum=np.zeros((145,561,4))
        np.add.at(accum,cells,np.column_stack([tone*weight[:,None],weight]))
        smooth=ndi.gaussian_filter(accum,(*sigma,0.),mode="nearest")
        val=np.stack([ndi.map_coordinates(x,p.T,order=1,mode="nearest") for x in np.moveaxis(smooth,-1,0)],axis=1)
        return val[:,:3]/np.maximum(.00001,val[:,3:])
    base=field(np.ones(len(y)),(2.4,3.8))
    mismatch=np.linalg.norm(y-base,axis=1)
    w=1./(1.+(mismatch/42.)**2)
    soft=field(w,(1.57,2.4))
    center=ease((23.-arc)/10.)
    # Source panels on the flanks are least affected by projected skin and cloth.
    ref=ease((arc-11.)/4.)*ease((25.-arc)/5.)
    if name=="chariot_archer":
        blue=ease((.51-z)/.085)*ease((z-.045)/.08)
        gold=ease((z-.48)/.12)*ease((.855-z)/.07)
        valid=1.-blue*ease((y[:,0]*1.3+6.-y[:,2])/10.)-gold*ease((y[:,2]-y[:,0]+4.)/13.)
        valid*=1.-ease((y.mean(1)-73.)/38.)
        ref*=.013+.987*np.clip(valid,0.,1.)
    elif name=="chariot":
        blue=ease((.91-z)/.08)*ease((z-.04)/.09)
        ref*=1.-.99*blue*ease((2.*y[:,0]+3.-y[:,2])/14.)
    elif name=="scythed_chariot":
        # The belt rises at both corners on the two-horse body.
        center=ease((20.-arc)/11.)
        ref=ease((arc-8.)/5.)*ease((21.-arc)/5.)
        blue=ease((z-.545)/.05)*ease((.895-z)/.08)
        ref*=1.-.99*blue*ease((2.3*y[:,0]+3.-y[:,2])/15.)
    else:raise ValueError(name)
    if (ref>.15).sum()<60:raise ValueError("Missing side panels")
    target=field(ref*w,(1.55,105.))
    tint=field(ref*w,(.96,100.))
    # Keep a broad falloff towards the floor, without carrying the driver's outline across it.
    edge=ease((z-.051)/.07)*ease((.95-z)/.10)*ease((34.75-arc)/2.)
    texture=(tint-target).clip(-12.,12.)
    residual=(y-soft).mean(1).clip(-16.,16.)
    estimate=target*(.87+.13*z[:,None])+.79*texture
    # Carry the observed texture from two lateral strips through the occlusion.
    donor=field(w,(.91,1.34))-field(w,(2.43,4.6))
    wave=17.+4.8*np.sin((s-34.)/4.5)
    sides=[]
    tree=cKDTree(p)
    for sign in (-1,1):
        _,near=tree.query(np.column_stack([z*144.,(35.+sign*wave)*8.]),k=3)
        sides.append((donor[near].mean((1,2))).clip(-8.,8.))
    t=ease((s-29.)/12.)
    grain=.73*((1.-t)*sides[0]+t*sides[1])
    estimate+=grain[:,None]
    if name=="scythed_chariot":
        center*=.95
    blend=(center*edge)[:,None]
    result=y+(soft-y)*(.72*edge)[:,None]
    result+=(estimate-result)*blend
    result+=.13*(edge*residual*(1.-center))[:,None]
    return np.rint(result.clip(0.,255.)).astype(np.uint8)


def repaint(src,scene,data,atlas,info):
    from refine_cart_palette import setup,chart
    kind,f,u,tex=setup(src)
    if tex.shape!=atlas.shape:raise ValueError("Check texture size")
    start=info["start"]
    labels=chart(kind,f,u,len(tex),start)
    interior,sz,guard=coordinates(src,scene,data,len(atlas),start)
    valid=labels[interior]==2
    if np.mean(valid)<.97:raise ValueError("Foreign surface")
    interior&=labels==2
    before=atlas[start:,start:][interior]
    result=atlas.copy()
    tile=result[start:,start:]
    tile[interior]=restore(before,sz[valid],src.name)
    dist,ids=ndi.distance_transform_edt(~interior,return_indices=True)
    margin=(dist<=1.5)&(dist>0)&(labels==2)&~guard
    tile[margin]=tile[tuple(ids[:,margin])]
    change=np.any(result!=atlas,axis=2)
    if change.sum()<1000 or change.sum()!=change[start:,start:][interior|margin].sum():
        raise ValueError("Check wall coverage")
    return result,dict(inner=len(before),margin=int(margin.sum()),changed=int(change.sum()))