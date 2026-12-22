"""Bake the shield and new skin without re-filtering surviving atlas islands."""
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates, gaussian_filter
from scipy.spatial import cKDTree
import trimesh
from night_hull import render, native
from refine_shield_fit import ROOT, OUT, SOURCE, read_mesh, face_pass, visible
from refine_shield_geometry import (C0,R0,RADIUS,RISE,THICK,CUT,ARM,FIST,HOLE,PLATE,GRIP,
                                    arm_rings,unit)
from refine_shield_pose import smooth


def sample_game(lib,part,pose,inner):
    """Gather only pixels showing the actual shell. Ignore hands, cape and background."""
    data=np.load(OUT/"observed.npz")
    ref,basis,scale,anchor=[data[k] for k in ("ref","basis","scale","anchor")]
    v,f,t=part["v"],part["f"],part["types"]
    q=pose["q"]
    buffers=face_pass(f)
    rot=pose["rots"][:,3]@R0
    c=pose["centres"][:,3]
    y,x=(np.indices((241,241))-120)*RADIUS/120
    r2=(x*x+y*y)/RADIUS**2
    pts=np.stack([x,-y,RISE*(1-r2)-THICK*inner],axis=-1).reshape(-1,3)
    total=np.zeros((len(pts),3))
    weights=np.zeros(len(pts))
    for k in [0,6,10,16,22,26]:
        for d in (range(18,30) if inner else range(4,14)):
            b=basis[d]
            cosine=(b[2]@rot[k,:,2])*(-1 if inner else 1)
            if cosine<.27: continue
            p=q[k]@b.T/scale
            p[:,:2]+=anchor
            ids=visible(lib,p,buffers,ref.shape[2])
            xy=(pts@rot[k].T+c[k])@b[:2].T/scale+anchor
            ix,iy=xy.round().astype(int).T
            j=ids[iy,ix]
            ok=(j>=0)&(t[j]>=PLATE)&(t[j]<GRIP)
            img=ref[d,k]
            rgba=np.column_stack([map_coordinates(ch,xy[:,::-1].T,order=1) for ch in img.transpose(2,0,1)])
            r,g,blue,alpha=rgba.astype(float).T
            ok &= (alpha>180)&((blue>=r*.88)|(abs(blue-r)<24))
            w=cosine**3*ok*(4.0 if (k==10 and d in (8,21)) else 1.)
            total+=w[:,None]*rgba[:,:3]
            weights+=w
    average=total/np.maximum(weights[:,None],1.e-6)
    weight=weights.reshape(x.shape)
    valid=(r2<.94)&(weight>.35)
    print("Inside" if inner else "Outside","source coverage",round(valid.sum()/(r2<.94).sum(),4),flush=True)
    return average.reshape(241,241,3),weight


def shell(atlas,part,pose):
    lib=native(ROOT)
    v,n,f,uv,rgb=read_mesh(SOURCE)
    # Front paint, orthographically transferred in the bind pose.
    p=(v-C0)@R0*[480/RADIUS,-480/RADIUS,480/RADIUS]+[512,512,0]
    old=render(lib,p,f,uv,rgb,1024)[:,:,:3].astype(float)
    y,x=(np.indices((1024,1024))-512.)/480
    rho=np.hypot(x,y)
    # Extend the last painted ring through the lip to give mipmaps a gutter.
    coord=np.stack([y,x])/np.maximum(1,rho/.98)*120+120
    front=None
    for inner in [False,True]:
        obs,w=sample_game(lib,part,pose,inner)
        def resample(a):
            return map_coordinates(a,coord,order=1)
        W=resample(w)
        sampled=np.stack([resample(w*ch) for ch in obs.transpose(2,0,1)],axis=-1)/np.maximum(W[:,:,None],.001)
        if not inner:
            mix=smooth(W/4)*(.11+.89*smooth((rho-.79)/.18))
            front=old*(1-mix[:,:,None])+sampled*mix[:,:,None]
            layer=front
        else:
            # Fallback on the covered side is an inferred continuation of the painted panels.
            mix=gaussian_filter(smooth(W/1.7),3.7)
            mix=np.minimum(mix,smooth(W/.4))
            inferred=front*(.54+.16*y[:,:,None])
            layer=inferred*(1-mix[:,:,None])+sampled*mix[:,:,None]
        # Narrow dark return and metal glint on the actual rolled edge.
        dark=smooth((rho-.958)/.016)
        bright=np.exp(-((rho-.977)/.005)**2)
        layer+=.69*(layer-gaussian_filter(layer,(5,5,0)))
        layer=layer*(1-.27*dark[:,:,None])+bright[:,:,None]*[38,39,42]
        row=int(inner)*1024
        atlas[row:row+1024,1024:]=np.clip(layer,1,255)
    print("Paint projected",flush=True)


def fabric(atlas):
    # Narrow atlas strips for the newly exposed cuirass, tunic, arm, fist and grip.
    yy,xx=np.indices((1024,1024))
    x=(xx-370)/1130
    z=1.6-(yy-18)/530
    seed=np.random.default_rng(77)
    def rgb(array):
        return np.clip(array+seed.normal(0,1.9,xx.shape)[:,:,None],2,255).astype(np.uint8)
    def mix(a,b,w):
        return np.asarray(a)*(1-w[:,:,None])+np.asarray(b)*w[:,:,None]
    stripe=np.cos(100*x+17*(z-.9)+24*np.maximum(x-.13,0))
    tunic=mix([19,21,91],[121,75,27],smooth((stripe-.12)*2.8))
    tunic*=np.clip(.77+.21*np.sin(74*x)-.17*np.cos(z*38),.4,1.2)[:,:,None]
    steel=28+17*np.cos(23*z+6*x)+12*np.sin(30*x)+21*np.exp(-((z-1.071)/.013)**2)
    steel=np.maximum(14,steel)
    body=mix(tunic,steel[:,:,None]*[.95,.96,1.06],smooth((z-1.003)*140))
    body=mix(body,[27,22,22],smooth((.028-abs(z-1.013))/.006))
    body=mix(body,[25,28,133],smooth((.035-abs(z-.715))/.008))
    body=mix(body,[21,25,108],smooth((z-1.385)*28))
    patch=rgb(body)
    u=(xx-40)/780
    s=(yy-564)/330
    wave=np.cos(2*np.pi*(u*13+.26*s))
    sleeve=mix([23,23,106],[135,83,36],smooth((wave+.51)*2.1))
    sleeve=mix(sleeve,[62,62,64],smooth((.272-s)*90))
    sleeve=mix(sleeve,[171,167,160],smooth((.01-abs(s-.259))/.006))
    sleeve=mix(sleeve,[25,27,163],smooth((s-.413)*120))
    sleeve=mix(sleeve,[168,112,78],smooth((s-.501)*180))
    sleeve=mix(sleeve,[76,75,77],smooth((s-.687)*170))
    sleeve=mix(sleeve,[101,60,37],smooth((s-.838)*210))
    sleeve=mix(sleeve,[32,28,23],smooth((.011-abs(s-.698))/.005))
    sleeve=mix(sleeve,[147,138,130],smooth((.007-abs(s-.812))/.004))
    sleeve=mix(sleeve,[28,28,40],smooth((.007-abs(s-.49))/.004))
    light=np.clip(.76+.26*np.cos(2*np.pi*(u-.03))+.095*np.cos(5*np.pi*u)+.12*wave,.36,1.28)
    patch[544:910]=rgb(sleeve*light[:,:,None])[544:910]
    fingers=.82+.17*np.cos((xx-32)*np.pi/27)+.05*np.cos(yy*.15)
    patch[910:]=rgb(fingers[:,:,None]*[146,93,61])[910:]
    patch[948:994,400:955]=rgb((.85+.17*np.cos(xx*.35))[:,:,None]*[71,44,28])[948:994,400:955]
    atlas[1024:,:1024]=patch

def mapping(part):
    v,f,t=part["v"],part["f"],part["types"]
    vo,n,fo,uv,rgb=read_mesh(SOURCE)
    kind=t//CUT
    tex=np.full((len(f),3,2),np.nan)
    old=kind==0
    tri=vo[fo[t[old]]].astype(float)
    for k in range(3):
        w=trimesh.triangles.points_to_barycentric(tri,v[f[old,k]])
        tex[old,k]=np.sum(uv[fo[t[old]]]*w[:,:,None],axis=1)*1023
    x,y,z=v.T
    keep=kind==1
    tex[keep]=np.column_stack((370+x*1130,1042+(1.6-z)*530))[f[keep]]
    path,rings=arm_rings()
    keep=kind==2
    p=v[f[keep]]
    idx=cKDTree(rings.reshape(-1,3)).query(p)[1]
    row,k=np.divmod(idx,rings.shape[1])
    a=k/rings.shape[1]
    a[(a.max(1)-a.min(1)>.55)[:,None]&(a<.45)]+=1
    tex[keep]=np.stack((40+780*a,1588+row*330/(len(path)-1)),axis=2)
    x,y,z=((v-C0)@R0).T
    keep=(kind==3)|(kind==4)
    tex[keep]=np.column_stack((169+y*1760,1990+x*210))[f[keep]]
    keep=kind==7
    tex[keep]=np.column_stack((680+y*1700,1994+x*260))[f[keep]]
    plate=kind==5
    coords=np.column_stack([1536+x*480/RADIUS,512-y*480/RADIUS])
    tex[plate]=coords[f[plate]]
    centre=(v[f]-C0)@R0
    mean=centre.mean(axis=1)
    back=plate&(mean[:,2]<RISE*(1-(mean[:,:2]**2).sum(1)/RADIUS**2)-.009)
    tex[back,:,1]+=1024
    if not np.all(np.isfinite(tex)) or tex.min()<-.01 or tex.max()>2047.01:
        raise ValueError([tex.min(),tex.max()])
    # Split only UV seams. All copies share a welded rest index and the exact same skin.
    key=np.column_stack((f.ravel(),np.rint(tex.reshape(-1,2)*1000).astype(np.int64)))
    keys,inv=np.unique(key,axis=0,return_inverse=True)
    return keys[:,0],np.ascontiguousarray(inv.reshape(-1,3),np.int32),np.ascontiguousarray(keys[:,1:]/2047000,np.float32)



def reproject(atlas,part,pose,tri,uv):
    """Project sprite detail onto visible texels of new armour, cloth and arm."""
    lib=native(ROOT)
    data=np.load(OUT/"observed.npz")
    ref,basis,scale,anchor=[data[k] for k in ("ref","basis","scale","anchor")]
    v,f,t=part["v"],part["f"],part["types"]
    q=pose["q"]
    kinds=t//CUT
    reused=np.where((kinds==1)|(kinds==2))[0]
    buffers=face_pass(f)
    # Map each covered texel back to its surface triangle and barycentric coordinates.
    xy=uv*2047-[0,1024]
    pseudo=np.column_stack([xy,np.zeros(len(uv))])
    face=visible(lib,pseudo,face_pass(tri[reused]),1024)
    row,col=np.where(face>=0)
    fi=reused[face[row,col]]
    verts=f[fi]
    bc=trimesh.triangles.points_to_barycentric(pseudo[tri[fi]],np.stack([col,row,col*0],axis=1))
    kind=kinds[fi]
    rest=(v[verts]*bc[:,:,None]).sum(1)
    zone=kind==2
    total=np.zeros((len(fi),3))
    weights=np.zeros(len(fi))
    normal=np.zeros_like(total)
    # Use the original walk in the side views, with lower weight on oblique views.
    for k in [1,6,10,15,20,25]:
        a,b,c=q[k,f].transpose(1,0,2)
        normals=unit(np.cross(b-a,c-a))
        xyz=(q[k,verts]*bc[:,:,None]).sum(1)
        normal+=normals[fi]
        for d in [0,1,2,3,4,5,7,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23]:
            cam=basis[d]
            p=q[k]@cam.T/scale
            p[:,:2]+=anchor
            ids=visible(lib,p,buffers,ref.shape[2])
            cos=(normals@cam[2])[fi]
            coords=xyz@cam[:2].T/scale+anchor
            x,y=coords.round().astype(int).T
            surface=ids[y,x]
            good=(cos>.28)&(surface>=0)&(kinds[surface]==kind)
            ii=np.where(good)[0]
            if not len(ii):continue
            rgba=np.column_stack([map_coordinates(ch,coords[ii,::-1].T,order=1)
                                  for ch in ref[d,k].transpose(2,0,1)]).astype(float)
            r,g,b,alpha=rgba.T
            w=(alpha>215)*cos[ii]**3
            if k==10 and d in (2,15,16,19):
                w*=36. if d==16 else 7.
            # Keep only visible clothing. Exclude the bright helmet, cape and
            # silver areas of the shield near occlusion boundaries.
            w*=np.where((rest[ii,2]<1.035)&(r>117),.08,1.)
            w*=np.where((zone[ii])&(b>1.3*r)&(b>135),.18,1.)
            w*=np.where((zone[ii])&(d<=12),.20,1.)
            w*=np.where((zone[ii])&(d>=15)&(d<=17),2.6,1.)
            w*=np.where((zone[ii])&(r>120)&(abs(b-r)<30),.1,1.)
            total[ii]+=rgba[:,:3]*w[:,None]
            weights[ii]+=w
    normal=unit(normal)
    # Smooth confidence at UV borders rather than soften the original atlas.
    sums=np.zeros((1024,1024,4))
    sums[row,col,:3]=total
    sums[row,col,3]=weights
    sums=gaussian_filter(sums,(1.6,1.6,0))
    rgb=sums[:,:,:3]/np.maximum(.00001,sums[:,:,3:])
    confidence=sums[row,col,3]
    blend=smooth(confidence/2.5)*np.where(zone,.56,.78)
    base=atlas[1024+row,col].astype(float)
    ambient=.71+.35*np.maximum(0,normal@unit(np.array([.6,-.4,.74])))
    ambient*=np.where(zone,.98,1)
    material=base*ambient[:,None]
    # Let the cloak cover the top of the rebuilt shoulder.
    top=smooth((rest[:,2]-1.395)/.048)
    material=material*(1-top[:,None])+top[:,None]*[21,27,122]
    target=material*(1-blend[:,None])+rgb[row,col]*blend[:,None]
    print("Transfer covered",len(fi),round((blend>.5).mean(),3),flush=True)
    pixels=np.zeros((1024,1024,4))
    pixels[row,col,:3]=target
    pixels[row,col,3]=1
    blur=gaussian_filter(pixels,(1.6,1.6,0))
    keep=blur[:,:,3]>.005
    core=blur[:,:,:3]/np.maximum(.001,blur[:,:,3:])
    diffuse=gaussian_filter(core,(5.,5.,0))
    detail=core+.62*(core-diffuse)
    atlas[1024:,:1024][keep]=np.clip(detail[keep],1,255)


def bake():
    part=np.load(OUT/"parts.npz")
    pose=np.load(OUT/"posed.npz")
    ids,f,uv=mapping(part)
    print("UV splits",len(ids),flush=True)
    np.savez(OUT/"uv.npz",ids=ids,f=f,uv=uv)
    atlas=np.empty((2048,2048,3),np.uint8)
    atlas[:1024,:1024]=read_mesh(SOURCE)[-1]
    fabric(atlas)
    reproject(atlas,part,pose,f,uv)
    shell(atlas,part,pose)
    Image.fromarray(atlas).save(OUT/"atlas.png",compress_level=3)


if __name__=="__main__":
    bake()
