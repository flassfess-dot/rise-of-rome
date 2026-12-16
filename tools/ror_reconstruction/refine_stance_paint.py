"""Sample the lower garment and floor in the existing UVs after a verified change in posture."""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from night_hull import render,native
from refine_source import ROOT
from refine_stance import ease,bootprints
from rig_gltf import read_mesh


def coordinates(path,body,tags,scale,start,side,high=False):
    xyz,_,faces,uv,tex=read_mesh(path)
    error,idx=cKDTree(body.vertices).query(xyz/scale)
    if error.max()>.0004 or len(np.unique(idx))!=len(tags):raise ValueError("Check stance UV weld")
    pos=body.vertices[idx]
    normals=body.vertex_normals[idx]
    kind=np.select([tags[idx]=="Driver",tags[idx]=="Deck"],[1,2],0)
    if np.ptp(kind[faces],axis=1).any():raise ValueError("Crossing figure boundary")
    coords=np.column_stack([uv*(len(tex)-1)-start,np.ones(len(uv))])
    grid=np.arange(256,dtype=np.uint8)
    lookup=np.zeros((256,256,3),np.uint8)
    lookup[:,:,0]=grid[None]
    lookup[:,:,1]=grid[:,None]
    lib=native(ROOT)
    def field(a,b):
        values=np.ascontiguousarray(np.column_stack([a,b]).clip(0,255)/255.,np.float32)
        return render(lib,coords,faces,values,lookup,side)
    labels=field(100*kind,128.+normals[:,2]*126.)
    mask=labels[:,:,3]>0
    code=labels[:,:,0]
    nz=(labels[:,:,1].astype(float)-128.)/126.
    sx,sy=(2.32,2.1) if high else (2.9,2.86)
    ab=field(pos[:,0]*sx+128,pos[:,1]*sy)
    x=(ab[:,:,0].astype(float)-128.)/sx
    y=ab[:,:,1].astype(float)/sy
    cd=field((pos[:,2]-48.)*2.52,128.+normals@[-74.,20.,95.])
    z=cd[:,:,0].astype(float)/2.52+48.
    light=(cd[:,:,1].astype(float)-128.)/122.
    figure=(code==100)&(y>11.)&(np.abs(x+5.)<35.)&(z<128.)
    if high:figure&=(y>23.)&(z<126.)
    deck=(code==200)&(nz>.9)&(z>(52. if high else 56.))
    use=figure|deck
    return mask,use,figure[use],x[use],y[use],z[use],light[use],nz[use]


def pick_samples(use,obs,support,blur=.84):
    side=len(use)
    weight=np.clip(support[:side,:side]/3.,0.,1.)
    smooth=ndi.gaussian_filter(weight,blur)
    target=ndi.gaussian_filter(obs[:side,:side].astype(np.float32)*weight[:,:,None],(blur,blur,0.))
    return target[use]/np.maximum(smooth[use,None],.001),smooth[use]


def occlusion(x,y,feet):
    from scipy.spatial import ConvexHull
    # Fall off from the actual projected soles, retaining a tight contact shadow.
    distance=np.full(len(x),np.inf)
    for foot in feet:
        a,b,c=ConvexHull(foot[:,:2]).equations.T
        gap=(a*x[:,None]+b*y[:,None]+c).max(axis=1)
        distance=np.minimum(distance,np.maximum(0.,gap))
    return 1.-.56*np.exp(-distance/3.5)-.28*np.exp(-distance/12.)


def shades(grids,picked,strength,old,feet,name="chariot_archer"):
    mask,use,person,x,y,z,light,nz=grids
    high=name!="chariot_archer"
    team=name=="scythed_chariot"
    if high:
        z=z+(4.6 if team else 4.)
        y=y-(26. if team else 22.)
    near=x< -5.
    shoe=person&(z<71.25+.4*light)
    if high:
        # Keep a visible ankle between the shaft of the boot and the upper strap.
        shoe=person&(z<(74. if team else 73.))
        if team:shoe|=person&(np.abs(z-79.6)<1.25)
    skin=person&~shoe&(z<(100. if high else 95.))
    dress=person&~shoe&~skin
    deck=~person
    value=old.astype(float)
    r,g,b=picked.T
    # Guard the white cloth, shaft of the boot and skin against the blue wall.
    leak=(b>1.08*r+3.)|(b>1.11*g+6.)
    def mix(section,prior,weight,down=.04):
        t=strength[section]*np.where(leak[section],down,weight)
        value[section]=prior+(picked[section]-prior)*t[:,None]
    edge=np.clip(.7+.43*light,.26,1.14)
    sole=np.interp(z,[57.,59.5,60.,61.2,68.9,69.8,71.5],[.35,.42,1.14,.91,.9,1.15,.85])
    leather=(sole*edge*np.where(near,1.,.51))[:,None]*[72.,48.,32.]
    mix(shoe,leather[shoe],.83)
    leg=edge*np.where(near,1.,.47)*np.interp(z,[71.,73.,79.,86.,94.],[.74,1.,1.,.9,.26])
    if high:leg*=np.where(near,1.31,.91)*np.interp(z,[83.,89.,94.,99.],[1.,1.24,2.34,1.])
    mix(skin,leg[skin,None]*[182.,134.,107.],.86)
    # A folded hem and a narrow, sloping stripe follow the surface into the shade.
    hem=z-(102.9+.067*(x+5.)+.13*(y-55.))
    if high:hem-=1.4
    fold=np.exp(-(hem/1.03)**2)
    lit=np.clip(.62+.027*(-x)+.28*light,.43,1.05)
    theta=np.arctan2(y-43.,x+5.)
    weave=1.+.035*np.cos(10*theta+.04*z)+.02*np.sin(17*theta-.1*z)
    strip=np.where(hem<0.,1.22,1.)-.67*fold
    if team:strip=1.-.44*np.exp(-((z-100.)/1.1)**2)
    cloth=(strip*lit*weave*np.clip(.9+.49*nz,.4,1.))[:,None]*[171.,154.,133.]
    mix(dress,cloth[dress],.86)
    fade=ease((128.-z[dress])/4.)
    value[dress]=old[dress]+(value[dress]-old[dress])*fade[:,None]
    shade=occlusion(x[deck],y[deck],feet)
    plank=old[deck]*(shade[:,None]*[1.16,1.22,1.19])
    if high:plank=old[deck]*(shade[:,None]*[.95,1.03,1.02])
    mix(deck,plank,.78)
    return np.rint(value.clip(0,255)).astype(np.uint8)


def plain_weave(grids,initial):
    _,_,person,x,y,z,light,nz=grids
    # Match the wide vertical fold on the untrimmed linen, excluding the dark inner band.
    use=person&(z>96.4)&(z<126.)
    q,r,h=x[use],y[use],z[use]
    base=initial.copy()
    turn=ease((r-44.)/19.)*ease((126.-h)/7.)
    fold=.21*np.exp(-((q+4.+.31*(h-108.))/2.1)**2)
    linen=np.clip(.68-.016*q+.17*light[use]-fold,.35,1.08)
    fabric=.98+.026*np.cos(1.03*q+.05*h)+.028*np.cos(.92*r-.16*h)
    shade=(.42+.58*ease((h-96.)/3.5))*(.92+.19*nz[use])
    colour=(linen*fabric*shade)[:,None]*[181.,163.,137.]
    value=initial[use].astype(float)
    weight=turn[:,None]*np.clip(.51+.007*np.abs(colour-value).mean(1,keepdims=True),.49,.94)
    base[use]=np.rint(value+(colour-value)*weight).clip(0,255).astype(np.uint8)
    return base


def margins(mask,use):
    # Never expand a changed texel onto another UV island or across its sampling border.
    distance,index=ndi.distance_transform_edt(~use,return_indices=True)
    halo=(distance<2.8)&~mask&~ndi.maximum_filter(mask&~use,5)
    return halo,index


def repaint(tex,grids,obs,support,start,feet,name="chariot_archer"):
    mask,use,*_=grids
    picked,strength=pick_samples(use,obs,support,.68)
    canvas=tex.copy()
    side=len(mask)
    patch=canvas[start:start+side,start:start+side]
    patch[use]=shades(grids,picked,strength,patch[use].astype(float),feet,name)
    if name=="scythed_chariot":patch[use]=plain_weave(grids,patch[use])
    halo,index=margins(mask,use)
    patch[halo]=patch[tuple(index[:,halo])]
    return canvas


def limits(path,reference,grids,start):
    """Check all texels, including padding. A hidden contact does not justify changing the box."""
    _,_,old_faces,old_uv,before=read_mesh(reference/"walk.glb")
    _,_,faces,uv,_=read_mesh(path)
    if not np.array_equal(old_faces,faces) or not np.array_equal(old_uv,uv):
        raise ValueError("Texture coordinates changed")
    mask,use,person,*_=grids
    halo,_=margins(mask,use)
    allowed=np.zeros(before.shape[:2],bool)
    side=len(mask)
    allowed[start:start+side,start:start+side]=use|halo
    return before,allowed


def audit_texture(canvas,tex,allowed,grids,start):
    mask,use,person,*_=grids
    delta=np.any(canvas!=tex,axis=2)
    if np.any(delta&~allowed):raise ValueError("Repaint outside the figure or deck")
    seen=delta[start:start+len(mask),start:start+len(mask)][use]
    if not np.any(seen&person) or not np.any(seen&~person):raise ValueError("Missing surface")
    return dict(driver=int(np.sum(seen&person)),deck=int(np.sum(seen&~person)),changed=int(delta.sum()))


def finish_stance(path,reference,body,tags,scale,start,side,obs,support,sole):
    grids=coordinates(path,body,tags,scale,start,side,reference.name!="chariot_archer")
    tex,allowed=limits(path,reference,grids,start)
    canvas=repaint(tex,grids,obs,support,start,bootprints(body.vertices,sole),reference.name)
    return canvas,audit_texture(canvas,tex,allowed,grids,start)