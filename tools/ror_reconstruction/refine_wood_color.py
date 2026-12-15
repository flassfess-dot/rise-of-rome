"""Preserve registered colours while excluding skin and gear from the cart's new UV charts."""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from night_hull import render,native
from refine_source import ROOT
from rig_gltf import read_mesh


def wood_texture(tex,path,mesh,roles,scale,start,name):
    from refine_woodwork import CARTS
    c=CARTS[name]
    xyz,_,faces,uv,_=read_mesh(path)
    error,ids=cKDTree(mesh.vertices).query(xyz/scale)
    if error.max()>.0004 or len(np.unique(ids))!=len(mesh.vertices):raise ValueError("Check texture geometry")
    side=len(tex)
    pos=mesh.vertices[ids]
    normals=mesh.vertex_normals[ids]
    tags=roles[ids]
    pal=["Deck","Body","Rail","Frame","Upright","Trim"]
    kind=np.zeros(len(ids))
    for j,k in enumerate(pal,1):kind[tags==k]=j
    mask=kind[faces[:,0]]>0
    f=np.ascontiguousarray(faces[mask],dtype=np.int32)
    screen=np.column_stack([uv*(side-1)-start,np.ones(len(uv))])
    grid=np.arange(256,dtype=np.uint8)
    lookup=np.zeros((256,256,3),np.uint8)
    lookup[:,:,0]=grid[None]
    lookup[:,:,1]=grid[:,None]
    def field(a,b):
        values=np.ascontiguousarray(np.column_stack([a,b]).clip(0,255)/255.,np.float32)
        return render(native(ROOT),screen,f,values,lookup,side-start)
    shade=(.73+.37*(normals@[-.47,-.40,.79])).clip(.32,1.12)
    xy=field(pos[:,0]*1.7+124,pos[:,1]*1.56+33)
    zt=field(pos[:,2]*1.3,kind*30)
    lit=field(shade*200,(normals[:,2]+1.)*127.)
    m=xy[:,:,3]>0
    u,v=np.nonzero(m)
    y0,x0=u+start,v+start
    x,y=(xy[m,0].astype(float)-124)/1.7,(xy[m,1].astype(float)-33)/1.56
    z=zt[m,0].astype(float)/1.3
    role=np.rint(zt[m,1]/30.).astype(int)
    light=lit[m,0].astype(float)/200.
    # Recessed floor under the driver. Taper the highlight towards the inside corners.
    h=(np.minimum(c.width-np.abs(x),y-c.front)-5.).clip(0,20)/20.
    light[role==1]*=(.76+.3*h[role==1])
    current=tex[y0,x0].astype(float)
    sin,cos=np.sin,np.cos
    wood=.91+.047*sin(x*3+y*.23)+.035*sin(x*6.-y*.26)
    seams=(np.mod(x+5.25,10.5)<.76)&(role==1)
    wood[seams]*=.62
    target=np.array([151.,100.,58.])*wood[:,None]
    height=(z-(c.z-3.))/((c.high-(c.high-c.low)*np.clip((y-c.tip)/(c.rear-c.tip),0,1))-(c.z-3.))
    panel=role==2
    metal=name=="scythed_chariot"
    colour=[89.,88.,98.] if metal else [181.,126.,72.]
    edge=(role==3)|(role==6)|(panel&((height<.072)|(height>.92)|(np.abs(lit[m,1].astype(float)-127)>100)))
    if metal:edge|=panel&(np.abs(height-.55)<.054)
    # Horizontal indigo bands follow the box in object space and stay parked during the walk.
    detail=.88+.094*cos(2.4*z)+.045*sin(.68*(x+y)+z)
    if name=="chariot_archer":detail*=.99+.19*cos(z*.65)
    target[panel]=np.array([39.,40.,200.])*detail[panel,None]
    target[edge]=colour
    timber=role==4
    target[timber]=[153.,100.,53.]*wood[timber,None]
    rack=role==5
    front=y<49.
    midline=np.where(front,13.8+(135.-z)*.437,84.2-(132.-z)*.414)
    lane=np.abs(y-midline)
    edging=np.where(front,z>=132.,z>=129.)|((z>58.)&(z<=61.))
    target[rack]=np.array([159.,100.,48.])*(.93+.065*np.cos(lane[rack,None]*3.1+z[rack,None]*.15))
    target[rack&(lane>=6.1)]*=[.49,.45,.4]
    target[rack&((lane>=7.7)|edging)]=[214.,156.,84.]
    target[role==6]=[54.,52.,53.]
    target[(role==6)&~front&(z>=143.)]=[48.,42.,205.]
    target[(role==6)&front&(z>=162.)]=[77.,80.,90.]
    # A thin specular ridge follows the top rail.
    band=role==3
    target[band]*=(.60+.88*(lit[m,1][band,None]/255.)**3)
    if metal:
        target[panel&~edge]*=[.95,.96,.96]
    # Two narrow highlights follow the rim rather than changing between frames.
    target[edge]*=(.78+.54*np.power(.5+.5*np.cos((height[edge]-.97)*96.),4))[:,None]
    target*=light[:,None]
    keep=(panel&~edge&(current[:,2]>current[:,0]*1.65))|(edge&(current[:,0]>current[:,2]*1.25))
    fade=np.where(keep,.55,np.where(role==1,.22,.11))
    value=target+np.clip(current-target,-95,95)*fade[:,None]
    out=tex.copy()
    out[y0,x0]=np.clip(value,0,255).round().astype(np.uint8)
    # Pad the gutters without touching another object's covered texels.
    coverage=render(native(ROOT),screen,np.ascontiguousarray(faces[screen[faces,0].min(1)>0],np.int32),
        np.ascontiguousarray(uv,np.float32),lookup,side-start)[:,:,3]>0
    distance,index=ndi.distance_transform_edt(~m,return_indices=True)
    band=(distance<2.8)&~coverage
    block=out[start:,start:]
    block[band]=block[tuple(index[:,band])]
    return out,{k:int((role==j).sum()) for j,k in enumerate(pal,1)}