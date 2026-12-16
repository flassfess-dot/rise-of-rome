"""Reproject visible paint and preserve separate responses for timber, paint and wheel rims."""
import json

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from night_hull import render,native
from refine_material import wheel_mapping
from refine_source import ROOT
from rig_gltf import read_mesh,read_glb,save_glb


def reproject(src,seq,base,original):
    """Fit the new surfaces at their own visibility, using all registered walking poses."""
    import torch
    from refine_color import refine,samples
    from refine_wood_color import support_map
    meta=json.loads((src/"corrective.json").read_bytes())["standing"]["tile"]
    start=original-meta["side"]-meta["trace_side"]
    rays,raw=samples(seq,30,base,rows=seq.period,cap=seq.period*32*seq.orbit.canvas_size**2)
    span=len(raw)-start
    # Exclude old surfaces and the line, retaining samples for the exposed interior from the fit.
    pos=rays[:,:2]*(len(raw)-1)
    keep=((pos>=start).all(1)&(pos<start+meta["side"]).all(1))|(pos>=original).all(1)
    view=rays[keep].clone()
    view[:,:2]=(pos[keep]-start)/(span-1)
    del rays,pos
    torch.cuda.empty_cache()
    support=support_map(view,span,0)
    obs=refine(raw[start:,start:].copy(),view,passes=46,diffusion=.16,anchor=.03,robust_floor=3.0)
    return start,obs,support,dict(views=32,phases=seq.period,rays=len(view),texels=int((support>=1.).sum()))


def field_map(part,body,labels,rig,scale):
    xyz,_,faces,uv,tex=read_mesh(part)
    error,idx=cKDTree(body.vertices).query(xyz/scale)
    if error.max()>.0004 or len(np.unique(idx))!=len(labels):raise ValueError("Check body UV weld")
    n=len(tex)
    pos=body.vertices[idx]
    normals=body.vertex_normals[idx]
    tag=labels[idx]
    roles=["Wheel.L","Wheel.R","Body","Deck","Upright","Trim","Rail","Frame"]
    kind=np.zeros(len(idx))
    for j,key in enumerate(roles,1):kind[tag==key]=j
    if np.ptp(kind[faces],axis=1).any():raise ValueError("Crossing material boundary")
    metal=wheel_mapping(body.vertices,rig,dict(shift=[0.,0.],fade=8.))[idx]
    if not np.array_equal(metal[:,1]<.5,(kind>0)&(kind<3)):raise ValueError("Wheel assignment")
    coords=np.column_stack([uv*(n-1),np.ones(len(uv))])
    grid=np.arange(256,dtype=np.uint8)
    lookup=np.zeros((256,256,3),np.uint8)
    lookup[:,:,0]=grid[None]
    lookup[:,:,1]=grid[:,None]
    lib=native(ROOT)
    def field(a,b):
        values=np.ascontiguousarray(np.column_stack([a,b]).clip(0,255)/255.,np.float32)
        return render(lib,coords,faces,values,lookup,n)
    raw=field(kind*26,metal[:,0]*250)
    mask=raw[:,:,3]>0
    use=mask&(raw[:,:,0]>13)
    codes=np.rint(raw[use,0]/26.).astype(int)
    radius=raw[use,1].astype(float)/5.
    del raw
    x,y=field(pos[:,0]*1.7+124,pos[:,1]*1.6+36)[use,:2].astype(float).T
    z,lit=field(pos[:,2]*1.23,128.+normals@[-61.,-55.,89.])[use,:2].astype(float).T
    nz=field(126.+normals[:,2]*126.,kind)[use,0].astype(float)
    return (tex.copy(),mask,use,codes,radius,(x-124.)/1.7,(y-36.)/1.6,z/1.23,
            (lit-128.)/121.,(nz-126.)/126.,metal)


def brightness(rgb,source,target,white=0.):
    """Apply a monotone curve, gradually reducing saturation on bright metal."""
    key=rgb.mean(1)
    value=np.interp(key,source,target)
    mix=white*np.clip((value-87.)/110.,0.,1.)
    return (rgb/np.maximum(key[:,None],1.)*(1-mix[:,None])+mix[:,None])*value[:,None]


def wheels(rgb,r):
    # Knots use the paired dark tones, mid-tones and bright tail in the registered views.
    copper=brightness(rgb,[0,24,39,50,59,66,73,90,135,255],[0,17,35,49,66,89,129,169,196,255],.42)
    steel=brightness(rgb,[0,24,33,51,73,88,95,115,180,255],[0,16,30,51,79,115,154,192,218,255],.82)
    transition=np.clip((r-42.1)/1.1,0.,1.)
    return copper+(steel-copper)*transition[:,None]

def paint(frame,original,start,obs,support):
    tex,mask,use,code,radius,x,y,z,light,nz,uv=frame
    tex=tex.copy()
    y0,x0=np.nonzero(use)
    raw=tex[use].astype(float)
    value=raw.copy()
    wheel=code<=2
    # Spokes are much narrower than the source highlights. Filter the rotating
    # surface lightly before applying contrast so that UV noise cannot sparkle.
    region=np.zeros(mask.shape,np.float32)
    region[y0[wheel],x0[wheel]]=1.
    sl=ndi.find_objects(region.astype(np.uint8))[0]
    part=region[sl]
    coords=part>.5
    strength=ndi.gaussian_filter(part,.98)
    detail=ndi.gaussian_filter(tex[sl].astype(np.float32)*part[:,:,None],(.98,.98,0.))
    smooth=detail[coords]/np.maximum(.001,strength[coords,None])
    body=.4*raw[wheel]+.6*smooth
    value[wheel]=wheels(body,radius[wheel])
    # Discard projections of clothing and shadows from the horse where possible.
    picked=np.zeros_like(raw)
    valid=~wheel
    iy,ix=y0[valid]-start,x0[valid]-start
    if np.min([iy.min(),ix.min()])<0:raise ValueError("Body outside its assigned UV chart")
    # Filter only the observations. Keep sharp edges defined in object space.
    weight=np.clip(support/3.,0.,1.)
    smooth=ndi.gaussian_filter(weight,.87)
    target=ndi.gaussian_filter(obs.astype(np.float32)*weight[:,:,None],(.87,.87,0.))
    picked[valid]=target[iy,ix]/np.maximum(smooth[iy,ix,None],.001)
    strength=np.zeros(len(raw))
    strength[valid]=smooth[iy,ix]
    red,green,blue=picked.T
    warm=(red>blue*1.14+3.)&(red>green*.94)
    dark=picked.max(1)<41.
    indigo=(blue>1.3*red+6.)&(blue>1.21*green)
    def blend(sel,prior,agree,factor):
        mix=(strength[sel]*np.where(agree[sel],factor,.06))[:,None]
        value[sel]=prior+(picked[sel]-prior).clip(-94,107)*mix
    wood=.91+.047*np.sin(x*3+y*.23)+.035*np.sin(x*6.-y*.26)
    shade=(.73+.37*light).clip(.32,1.14)
    # The upper crown is wood. The pigment stops along a lower curved border.
    panel=code==3
    boundary=81.+8.*np.clip((y-10.)/53.,0.,1.)
    edge=np.abs(z-boundary)
    trim=panel&((edge<1.6)|(z<58.)|(np.abs(nz)>.71))
    paint=panel&(z<boundary)&~trim
    upper=panel&~trim&~paint
    line=(.86+.22*np.cos(z*.68)+.057*np.cos(x*1.9+y*2.7)+.035*np.sin(2.4*z))
    glaze=(shade*line)[:,None]*[36.,37.,186.]
    blend(paint,glaze[paint],indigo|dark,.71)
    band=shade*wood*(.9+.08*np.sin(z*1.35))*(.82+.38*(nz+1.)*.5)
    blend(upper,band[upper,None]*[92.,60.,31.],warm|dark,.75)
    accent=shade*(.69+.67*np.maximum(0.,nz)**2+.48*np.clip(1.-edge,0.,1.))
    blend(trim,accent[trim,None]*[173.,117.,57.],warm,.49)
    deck=code==4
    value[deck]=raw[deck]*(.51+.31*np.clip((38.-abs(x[deck]))/25.,0.,1.))[:,None]
    post=code==5
    blend(post,brightness(raw[post],[0,29,42,54,69,79,86,115,255],
                         [0,14,30,44,68,93,109,138,255]),warm|dark,.41)
    cap=code==6
    blend(cap,brightness(raw[cap],[0,26,38,55,65,76,82,120,255],
                        [0,16,30,53,78,103,114,144,255]),np.where(y>54.,indigo|dark,~indigo),.51)
    rail=code==7
    stripe=.72+.96*np.clip(nz,0.,1.)**5
    blend(rail,brightness(raw[rail],[0,32,46,67,95,117,126,180,255],
                     [0,17,31,53,94,129,161,205,255],.45)*stripe[rail,None],warm|dark,.55)
    frame=code==8
    add=frame&(y0>=original)&(x0>=original)
    rest=frame&~add
    blend(add,(shade*wood)[add,None]*[103.,69.,36.],warm|dark,.56)
    blend(rest,raw[rest]*.94,warm|dark,.43)
    tex[use]=np.rint(value.clip(0,255)).astype(np.uint8)
    # Gutter fill must leave the entire foot, harness and figure charts unchanged.
    # Work in small bounding boxes, using all of the original labels as obstacles.
    protect=ndi.maximum_filter(mask&~use,5)
    for j in np.unique(code):
        select=code==j
        if not select.any():continue
        h,w=y0[select],x0[select]
        block=np.s_[max(0,h.min()-3):h.max()+4,max(0,w.min()-3):w.max()+4]
        region=np.zeros_like(mask)
        region[h,w]=True
        distance,ids=ndi.distance_transform_edt(~region[block],return_indices=True)
        border=(distance<2.8)&~mask[block]&~protect[block]
        section=tex[block]
        section[border]=section[tuple(ids[:,border])]
    return tex,uv


def finish_atlas(source,seq,base,parent,body,skin,shape,tags,scale,stance=None,sole=None):
    from refine_opening_uv import write
    original=write(source/"walk.glb",base,parent,body,skin,shape,np.arange(len(body.vertices)),
                   np.arange(len(parent.faces)),scale,extent=256)
    start,obs,support,stats=reproject(source,seq,base,original)
    fields=field_map(base,body,tags,skin,scale)
    meta=json.loads((source/"corrective.json").read_bytes())
    tile=meta["standing"]["tile"]
    if stance:
        from refine_stance_paint import finish_stance
        tex,stats["stance"]=finish_stance(base,stance,body,tags,scale,start,tile["side"],obs,support,sole)
        uv=fields[-1]
    else:
        tex,uv=paint(fields,original,start,obs,support)
    tile["finish"]=dict(stats,side=len(tex)-original,
        material="Estimated warm metallic spokes and neutral rim",second_uv=int((uv[:,1]<.5).sum()))
    return tex,tile,meta["texture"],uv


def save_finish(base,dest,tex,uv):
    from refine_color import replace_atlas
    from refine_material import wheel_material
    replace_atlas(base,dest,tex)
    tree,data=read_glb(dest)
    binary=bytearray(data)
    wheel_material(tree,binary,uv,True,True)
    save_glb(tree,binary,dest)