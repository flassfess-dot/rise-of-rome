"""Source fitting on the visible surfaces, with a colour prior for concealed material."""
import numpy as np
from scipy.spatial import cKDTree
from scipy import ndimage as ndi

from night_hull import render,native
from refine_source import ROOT
from rig_gltf import read_mesh


def paint_interior(tex,path,mesh,inside,scale,start=1536):
    xyz,_,faces,uv,_=read_mesh(path)
    error,ids=cKDTree(mesh.vertices).query(xyz/scale)
    if error.max()>.0004 or len(np.unique(ids))!=len(mesh.vertices):
        raise ValueError("Check geometry of texture")
    patch=(uv*(len(tex)-1)>=start).all(1)
    if np.ptp(patch[faces].astype(int),axis=1).any():raise ValueError("Shared material edge")
    area=faces[patch[faces[:,0]]]
    side=len(tex)-start
    # Draw rest height and a diffuse gradient in the new charts.
    points=np.column_stack([uv*(len(tex)-1)-start,np.zeros(len(uv))])
    shade=np.clip(.54+.46*(mesh.vertex_normals[ids]@[-.35,-.34,.86]),.34,1.)
    coords=np.column_stack([mesh.vertices[ids,2]/220.,.02+.43*shade+inside[ids]*.52])
    chart=np.zeros((512,512,3))
    heights=np.linspace(0,220,512)
    # Choose the prior separately for the shoe, skin, tunic, sash and exposed cart.
    cloth=np.asarray([[99,66,42],[125,89,61],[188,145,100],[109,76,51],[181,160,129],
                      [158,138,117],[47,51,196],[28,31,135],[119,82,49],[171,114,80],[184,130,89]])
    layer=np.searchsorted([61,65,86,98,101,128,131,139,143,158],heights)
    pattern=cloth[layer]
    for row in range(512):
        t=row/511.
        actor=t>.5
        a=np.clip((t-.02-.52*int(actor))/.43,.3,1.)
        chart[row]=a*(pattern if actor else np.array([114,78,50]))
    ref=render(native(ROOT),points,np.ascontiguousarray(area,np.int32),
               np.ascontiguousarray(coords,np.float32),chart.round().astype(np.uint8),side)
    blank=ref[:,:,3]==0
    if not (~blank).any():raise ValueError("No UV coverage")
    lookup=ndi.distance_transform_edt(blank,return_distances=False,return_indices=True)
    result=tex.copy()
    result[start:,start:]=ref[:,:,:3][tuple(lookup)]
    return result,int((~blank).sum())


def separate_colours(tex,path,mesh,inside,scale,start,name="chariot_archer"):
    """Keep projected colours on visible regions. Bound colour leakage in hidden areas."""
    xyz,_,faces,uv,_=read_mesh(path)
    error,ids=cKDTree(mesh.vertices).query(xyz/scale)
    if error.max()>.0004 or len(np.unique(ids))!=len(mesh.vertices):raise ValueError("Check texture geometry")
    side=len(tex)
    # Interpolate rest position and material identity across the actual UV triangles.
    vs=mesh.vertices[ids]
    normals=mesh.vertex_normals[ids]
    light=np.clip(.74+.29*(normals@[-.38,-.55,.77]),.43,1.08)
    owner=inside[ids]
    screen=np.column_stack([uv*(side-1),np.ones(len(uv))])
    grid=np.arange(256,dtype=np.uint8)
    lookup=np.zeros((256,256,3),np.uint8)
    lookup[:,:,0]=grid[None]
    lookup[:,:,1]=grid[:,None]
    def field(a,b):
        values=np.ascontiguousarray(np.column_stack([a,b]).clip(0,255)/255.,np.float32)
        return render(native(ROOT),screen,faces,values,lookup,side)
    xy=field(vs[:,0]*1.6+125,vs[:,1]*1.5+65)
    zm=field(vs[:,2],(light-.3)*137+owner*137)
    mask=xy[:,:,3]>0
    y0,x0=np.nonzero(mask)
    x,y=(xy[mask,0].astype(float)-125.)/1.6,(xy[mask,1].astype(float)-65.)/1.5
    z=zm[mask,0].astype(float)
    driver=zm[mask,1]>=128
    lit=.30+(zm[mask,1].astype(float)-driver*137)/137.
    valid=(y0>=start)&(x0>=start)
    cart=(~driver)&(np.abs(x+5.)<31.)&(y>11.)&(y<77.)&(z>=54.)&(z<=124.)
    rx,ry,rz=x.copy(),y.copy(),z.copy()
    if name!="chariot_archer":
        from refine_cabin import station
        _,cy,height,waist=station(name)
        # Only the freshly exposed interior uses the new cloth or wood prior.
        # Keep the source colours where side rails or the upper body are visible.
        cart=(~driver)&valid&(np.abs(x+3.)<37.)&(y>18.)&(y<103.)&(z>=height-.5)&(z<=120.)
        z=np.interp(z,[height,height+7.,96.,124.,136.,205.],[57.4,65.,98.,128.,139.,205.])
        y-=np.interp(z,[57.,105.,137.],[cy-41.,.5*(cy-41.+waist-33.),waist-33.])
    hand=(driver&(rx>1.)&(rx<26.)&(ry<29.)&(rz>112.)&(rz<155.)) if name!="chariot_archer" else np.zeros(len(x),bool)
    outer=(driver&(rx>6.)&(ry< -15.)&(rz<151.)) if name=="chariot_archer" else np.zeros(len(x),bool)
    target=(driver&(z<=141.)&valid)|cart|hand|outer
    hand,outer,rx,ry,rz=[u[target] for u in (hand,outer,rx,ry,rz)]
    in_patch=mask.copy()
    in_patch[mask]=target
    result=tex.copy()
    y0,x0=y0[target],x0[target]
    x,y,z,driver,lit,valid=[u[target] for u in (x,y,z,driver,lit,valid)]
    current=tex[y0,x0].astype(float)
    light=lit[:,None]
    theta=np.arctan2(y-39,x+5)
    cloth=(.97+.052*np.cos(9*theta+z*.051)+.03*np.sin(17*theta-.05*z))[:,None]
    # The visible belt defines the upper edge. Its lower edge and the hem use the same height on all sides.
    pants=np.where((z<101)[:,None],[130.,103.,75.],[181.,161.,135.])*light*cloth
    pants=np.where((z>=128.)[:,None],[36.,40.,161.]*light,pants)
    if name=="scythed_chariot":
        pants=np.where((z<136.)[:,None],[164.,146.,123.]*light*cloth,[64.,45.,31.]*light)
    else:
        pants=np.where((z>=139.)[:,None],[71.,46.,26.]*light,pants)
    skin=[166.,116.,82.]*light
    shoes=[95.,62.,41.]*light
    legs=np.where((z<=65.)[:,None],shoes,skin)
    person=np.where((z<98)[:,None],legs,pants)
    deck=np.where((z<=62.)[:,None],[97.,66.,38.],[36.,35.,105.])*light
    deck*=np.where((z<=62.)[:,None],.91+.045*np.cos(x[:,None]*1.7),.81+.12*np.cos(z[:,None]*.7))
    guided=np.where(driver[:,None],person,deck)
    strength=np.where(driver,np.where(z<99,1.,np.where(z<128,.79,.43)),np.where(valid,.93,.8))
    if name!="chariot_archer":
        guided[hand]=np.array([184.,132.,95.])*light[hand]
        if name=="chariot":
            cuff=hand&(rz>=133.)&(rz<144.)
            guided[cuff]=np.array([200.,139.,61.])*light[cuff]
        strength[hand]=.66
        strength[driver&(rz>136.)&~hand]=.43
    else:
        guided[outer]=np.array([173.,115.,58.])*light[outer]
        strength[outer]=.82
    # Keep a small amount of the viewed colour pattern without letting the other object's palette take over.
    bound=np.where(driver[:,None],[36.,36.,38.],[26.,27.,40.])
    cleaned=guided+np.clip(current-guided,-bound,bound)*.35
    colour=current+(cleaned-current)*strength[:,None]
    result[y0,x0]=np.clip(colour,0,255).round().astype(np.uint8)
    distance,indices=ndi.distance_transform_edt(~mask,return_indices=True)
    band=(distance>0)&(distance<2.8)&in_patch[tuple(indices)]
    result[band]=result[tuple(indices[:,band])]
    return result,dict(driver=int(driver.sum()),cart=int((~driver).sum()),borders=int(band.sum()))