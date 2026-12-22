"""Bake the shield and new skin without re-filtering surviving atlas islands."""
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates, gaussian_filter
import trimesh
from night_hull import render, native
from watchmesh import ROOT,read_mesh,face_pass,visible,unit
from plate_solid import settings,CUT,ARM,PLATE,GRIP,ramp as smooth
from plate_inner import finish_inner
from refine_shield_color import fabric



def sample_game(lib,part,pose,inner,cfg):
    """Gather only pixels showing the actual shell. Ignore hands, cape and background."""
    data=np.load(cfg.dest/"observed.npz")
    ref,basis,scale,anchor=[data[k] for k in ("ref","basis","scale","anchor")]
    v,f,t=part["v"],part["f"],part["types"]
    q=pose["q"]
    buffers=face_pass(f)
    rot=pose["rots"][:,3]@cfg.r
    c=pose["centres"][:,3]
    y,x=(np.indices((241,241))-120)/120
    edge,e=cfg.profile(x*cfg.w,-y*cfg.h)
    r2=edge**2
    pts=np.stack([x*cfg.w,-y*cfg.h,e-cfg.th*inner],axis=-1).reshape(-1,3)
    total=np.zeros((len(pts),3))
    weights=np.zeros(len(pts))
    for k in [0,6,10,16,22,26]:
        for d in range(0,32):
            b=basis[d]
            cosine=(b[2]@rot[k,:,2])*(-1 if inner else 1)
            if cosine<.27: continue
            p=q[k]@b.T/scale
            p[:,:2]+=anchor
            ids=visible(lib,p,buffers,ref.shape[2])
            xy=(pts@rot[k].T+c[k])@b[:2].T/scale+anchor
            ix,iy=xy.round().astype(int).T
            j=ids[iy.clip(0,len(ids)-1),ix.clip(0,len(ids)-1)]
            ok=(j>=0)&(t[j]>=PLATE)&(t[j]<GRIP)
            img=ref[d,k]
            rgba=np.column_stack([map_coordinates(ch,xy[:,::-1].T,order=1) for ch in img.transpose(2,0,1)])
            r,g,blue,alpha=rgba.astype(float).T
            ok &= (alpha>175)
            w=cosine**3*ok*(4.0 if (k==10 and d in (8,21)) else 1.)
            total+=w[:,None]*rgba[:,:3]
            weights+=w
    average=total/np.maximum(weights[:,None],1.e-6)
    weight=weights.reshape(x.shape)
    valid=(r2<.94)&(weight>.35)
    print("Inside" if inner else "Outside","source coverage",round(valid.sum()/(r2<.94).sum(),4),flush=True)
    return average.reshape(241,241,3),weight


def shell(atlas,part,pose,cfg):
    lib=native(ROOT)
    v,n,f,uv,rgb=read_mesh(cfg.path)
    # Front paint, orthographically transferred in the bind pose.
    p=(v-cfg.c)@cfg.r*[480/cfg.w,-480/cfg.h,480/cfg.w]+[512,512,0]
    region=p[f,2].min(1)>-200
    old=render(lib,p,f[region],uv,rgb,1024)[:,:,:3].astype(float)
    y,x=(np.indices((1024,1024))-512.)/480
    rho=cfg.profile(x*cfg.w,-y*cfg.h)[0]
    # Extend the last painted ring through the lip to give mipmaps a gutter.
    coord=np.stack([y,x])/np.maximum(1,rho/.98)*120+120
    front=None
    for inner in [False,True]:
        obs,w=sample_game(lib,part,pose,inner,cfg)
        def resample(a):
            return map_coordinates(a,coord,order=1)
        W=resample(w)
        sampled=np.stack([resample(w*ch) for ch in obs.transpose(2,0,1)],axis=-1)/np.maximum(W[:,:,None],.001)
        if not inner:
            mix=smooth(W/4)*(.24+.54*smooth((rho-.74)/.21))
            mix=np.maximum(mix,(old.sum(2)<3)*smooth(W/.2))
            front=old*(1-mix[:,:,None])+sampled*mix[:,:,None]
            layer=front
        else:
            # Fallback on the covered side is an inferred continuation of the painted panels.
            mix=gaussian_filter(smooth(W/1.7),3.7)
            mix=np.minimum(mix,smooth(W/.4))
            inferred=front*(.55+.09*y[:,:,None])
            if cfg.rect:inferred=.6*inferred+.4*np.array([44,39,50])
            layer=inferred*(1-mix[:,:,None])+sampled*mix[:,:,None]
        # Narrow dark return and metal glint on the actual rolled edge.
        dark=smooth((rho-.958)/.016)
        bright=np.exp(-((rho-.977)/.005)**2)
        layer+=.69*(layer-gaussian_filter(layer,(5,5,0)))
        layer=layer*(1-.27*dark[:,:,None])+bright[:,:,None]*[38,39,42]
        row=int(inner)*1024
        atlas[row:row+1024,1024:]=np.clip(layer,1,255)
    print("Paint projected",flush=True)


def mapping(part,cfg):
    v,f,t=part["v"],part["f"],part["types"]
    vo,n,fo,uv,rgb=read_mesh(cfg.path)
    kind=t//CUT
    tex=np.full((len(f),3,2),np.nan)
    old=kind==0
    tri=vo[fo[t[old]]].astype(float)
    for k in range(3):
        w=trimesh.triangles.points_to_barycentric(tri,v[f[old,k]])
        tex[old,k]=np.sum(uv[fo[t[old]]]*w[:,:,None],axis=1)*1023
    x,y,z=v.T
    keep=kind==1
    if cfg.sling:
        cu,cv,_=((v-cfg.c)@cfg.r).T
    else:
        cu,cv=x+.08*y,z
    a,b=cu[f[keep]].min(),cu[f[keep]].max()
    c,d=cv[f[keep]].min(),cv[f[keep]].max()
    tex[keep]=np.column_stack([28+962*(cu-a)/(b-a),1048+484*(d-cv)/(d-c)])[f[keep]]
    for upper,left,right,start,end in [(True,cfg.S,cfg.E,.05,.535),(False,cfg.E,cfg.H,.545,.96)]:
        keep=(kind==2)&((t<ARM+12000)==upper)
        if not np.any(keep):continue
        axis=unit(right-left)
        cross=unit(np.cross(axis,[1,0,0]))
        ortho=unit(np.cross(axis,cross))
        p=v[f[keep]]-left
        r=np.arctan2(p@cross,p@ortho)/np.pi*.5+.5
        r[(r.max(1)-r.min(1)>.55)[:,None]&(r<.45)]+=1
        zrel=start+(end-start)*np.clip(p@axis/np.linalg.norm(right-left),-.10,1.05)
        tex[keep]=np.stack((40+614*r,1588+zrel*330),axis=2)
    x,y,z=((v-cfg.c)@cfg.r).T
    keep=(kind==3)|(kind==4)
    tex[keep]=np.column_stack((169+y*1760,1990+x*210))[f[keep]]
    keep=kind==7
    tex[keep]=np.column_stack((680+y*1700,1994+x*260))[f[keep]]
    plate=kind==5
    coords=np.column_stack([1536+x*480/cfg.w,512-y*480/cfg.h])
    tex[plate]=coords[f[plate]]
    centre=(v[f]-cfg.c)@cfg.r
    mean=centre.mean(axis=1)
    back=plate&(mean[:,2]<cfg.profile(mean[:,0],mean[:,1])[1]-.010)
    tex[back,:,1]+=1024
    if not np.all(np.isfinite(tex)) or tex.min()<-.01 or tex.max()>2047.01:
        raise ValueError([tex.min(),tex.max()])
    # Split only UV seams. All copies share a welded rest index and the exact same skin.
    key=np.column_stack((f.ravel(),np.rint(tex.reshape(-1,2)*1000).astype(np.int64)))
    keys,inv=np.unique(key,axis=0,return_inverse=True)
    return keys[:,0],np.ascontiguousarray(inv.reshape(-1,3),np.int32),np.ascontiguousarray(keys[:,1:]/2047000,np.float32)



def reproject(atlas,part,pose,tri,uv,cfg):
    """Project sprite detail onto visible texels of new armour, cloth and arm."""
    lib=native(ROOT)
    data=np.load(cfg.dest/"observed.npz")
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
    for k in [2,10,19,26]:
        a,b,c=q[k,f].transpose(1,0,2)
        normals=unit(np.cross(b-a,c-a))
        xyz=(q[k,verts]*bc[:,:,None]).sum(1)
        normal+=normals[fi]
        for d in [0,1,3,5,8,11,13,14,15,16,17,18,19,20,21,23,26,29]:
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
            w*=np.where((zone[ii])&(d<=11),.30,1.)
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
    blend=smooth(confidence/2.5)*np.where(zone,.84,.86)
    base=atlas[1024+row,col].astype(float)
    ambient=.71+.35*np.maximum(0,normal@unit(np.array([.6,-.4,.74])))
    ambient*=np.where(zone,.98,1)
    material=base*ambient[:,None]
    # Reconstruct unseen areas from the adjacent tunic, bronze or iron.
    z=rest[:,2]
    metal=[102,72,48] if cfg.name in ("broadsword","hoplite","heavy_cavalry") else [73,72,77]
    torso=np.tile(metal,(len(rest),1)).astype(float)
    if cfg.sling:
        torso[:]=[139,86,59]
    else:
        if cfg.name=='heavy_cavalry':
            torso[z<1.78]=[71,48,29]
        else:
            tunic=z<.99
            torso[tunic]=[30,30,116]
            if cfg.name=='hoplite':
                torso[tunic&(np.sin((rest[:,0]+.55*rest[:,1])*128)>.24)]=[102,63,29]
            if cfg.name=='phalanx':torso[tunic]=[44,39,45]
        torso[zone]=[155,108,76]
        border=(cfg.S[2]+cfg.E[2])*.5
        torso[zone&(z>border)]=[29,30,112]
        torso[zone&(z>border+.062)]=metal
        if cfg.name=='phalanx':
            torso[zone]=[77,76,80]
            torso[zone&(z>border)&(z<border+.061)]=[21,22,102]
    material=torso*ambient[:,None]*(.89+.10*np.sin(134*z))[:,None]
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


def bake(name):
    cfg=settings(name)
    part=np.load(cfg.dest/"parts.npz")
    pose=np.load(cfg.dest/"posed.npz")
    ids,f,uv=mapping(part,cfg)
    print("UV splits",len(ids),flush=True)
    np.savez(cfg.dest/"uv.npz",ids=ids,f=f,uv=uv)
    atlas=np.empty((2048,2048,3),np.uint8)
    atlas[:1024,:1024]=read_mesh(cfg.path)[-1]
    fabric(atlas)
    reproject(atlas,part,pose,f,uv,cfg)
    shell(atlas,part,pose,cfg)
    finish_inner(atlas,cfg)
    Image.fromarray(atlas).save(cfg.dest/"atlas.png",compress_level=3)


if __name__=="__main__":
    import sys
    bake(sys.argv[1])
