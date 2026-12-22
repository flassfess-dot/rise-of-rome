"""Close the cut, rebuild the bent left arm and model both surfaces of the shield."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
import trimesh

from refine_opening_field import solid
from refine_shield_fit import OUT, SOURCE, RADIUS, RISE, THICK, frame, read_mesh

CUT, ARM, FIST, HOLE, PLATE, BACK, GRIP = [i*100000 for i in range(1,8)]
C0 = np.array([.177,-.292,1.128])
R0 = frame(.116,.018)
S0 = np.array([.241,-.037,1.357])
E0 = np.array([.326,-.172,1.222])


def unit(a):
    return a / np.linalg.norm(a,axis=-1,keepdims=True)


def loft(rings, start):
    """Join oriented rings; cap at both ends. Return an oriented solid."""
    n,m,_=rings.shape
    a=np.arange((n-1)*m).reshape(-1,m)
    b=np.roll(a,-1,axis=1)
    f=np.vstack([np.stack((a,b,b+m),-1).reshape(-1,3), np.stack((a,b+m,a+m),-1).reshape(-1,3)])
    i=np.arange(1,m-1)
    bottom=np.column_stack((i*0,i+1,i))
    f=np.vstack((f,bottom,bottom[:,::-1]+(n-1)*m))
    pts=rings.reshape(-1,3)
    if trimesh.Trimesh(pts,f,process=False).volume<0:
        f=f[:,::-1]
    return solid(pts,f,start)


def wall():
    # A height field in X,Z closes the torso from below the knee guard to the collar.
    # Preserve the sword arm at negative X and the drape at positive Y.
    x,z=np.meshgrid(np.linspace(-.27,.68,70),np.linspace(.646,1.572,75))
    skirt=np.clip((1.04-z)/.26,0,1)
    shoulder=np.clip((z-1.23)/.17,0,1)
    curve=PchipInterpolator([-.35,-.19,-.11,0,.118,.185,.23,.287,.345,.7],
                            [-.24,-.202,-.182,-.178,-.151,-.094,.005,.089,.148,.22])
    front=curve(x-.039*skirt-.025*shoulder)-.018*skirt
    front-=np.clip((.732-z)/.086,0,1)**2*.30
    front-=np.clip((z-1.473)/.099,0,1)**2*.29
    # Regular closed slab, triangulated finely so the new surface can follow the chest.
    ny,nx=x.shape
    grid=np.arange(x.size).reshape(x.shape)
    a=grid[:-1,:-1].ravel()
    top=np.vstack([np.column_stack([a,a+1,a+nx]),np.column_stack([a+1,a+nx+1,a+nx])])
    rim=np.r_[grid[0,:-1],grid[:-1,-1],grid[-1,:0:-1],grid[:0:-1,0]]
    j=np.roll(rim,-1)
    h=x.size
    faces=np.vstack([top,top[:,::-1]+h,np.column_stack([j,rim,rim+h]),np.column_stack([j,rim+h,j+h])])
    pts=np.column_stack([x.ravel(),front.ravel(),z.ravel()])
    floor=pts.copy()
    floor[:,1]=-.99
    return solid(np.vstack([pts,floor]),faces[:,::-1],CUT)


def source():
    v,n,f,uv,rgb=read_mesh(SOURCE)
    base,ix,inv=np.unique(v,axis=0,return_index=True,return_inverse=True)
    obj=solid(base,inv.reshape(-1)[f])
    return obj


def cut():
    body=source()-wall()
    parts=sorted(body.decompose(),key=lambda m:-m.volume())
    print('Torso',[(k.num_tri(),round(k.volume(),6)) for k in parts[:5]])
    if len(parts)>1 and parts[1].volume()>.00025:
        raise ValueError("Check detached parts")
    return parts[0]


def arrays(obj):
    m=obj.to_mesh64()
    return np.asarray(m.vert_properties[:,:3]),np.array(m.tri_verts,dtype=np.int32),np.array(m.face_id,dtype=int)


def slices(obj,name):
    from PIL import Image,ImageDraw
    v,f,t=arrays(obj)
    pic=Image.new("RGB",(1320,720),"#1c2a38")
    pen=ImageDraw.Draw(pic)
    for i,z in enumerate([.76,.91,1.04,1.135,1.19,1.235,1.33,1.42]):
        x0=330*(i%4)+126
        y0=360*(i//4)+210
        for g in np.arange(-.5,.65,.1):
            pen.line((x0+g*300,y0-180,x0+g*300,y0+140),fill="#354555")
            pen.line((x0-120,y0+g*300,x0+198,y0+g*300),fill="#354555")
        pen.text((x0-110,y0-175),str(z))
        for idx in np.where((v[f,2].min(1)<=z)&(v[f,2].max(1)>z))[0]:
            p=v[f[idx]]
            a=p[(p[:,2]>z)!=(np.roll(p,1,axis=0)[:,2]>z)]
            b=np.roll(p,1,axis=0)[(p[:,2]>z)!=(np.roll(p,1,axis=0)[:,2]>z)]
            crossing=(a+(b-a)*((z-a[:,2])/(b[:,2]-a[:,2]))[:,None])[:,:2]
            pen.line(list(map(tuple,crossing*300+[x0,y0])),fill=["#a2bdd9","#5fe0b0","#ed9766","#ffdab6","#c0c0c0","#7395ff","#93aafa","#fff28e"][t[idx]//CUT],width=2)
    pic.save(OUT/name)

def tube(path, radius, side, n=32):
    normal=unit(np.gradient(path,axis=0))
    v=unit(np.cross(normal,side))
    u=np.cross(v,normal)
    angle=np.arange(n)*np.pi*2/n
    return path[:,None]+np.array(radius)[:,None,None]*(
        np.cos(angle)[None,:,None]*u[:,None]+np.sin(angle)[None,:,None]*v[:,None])


def shield():
    # Dome, rolled lip, then the concave return. The grip is part of the same solid.
    radius=np.linspace(.009,RADIUS-.012,28)
    h=RISE*(1-(radius/RADIUS)**2)
    profile=list(zip(radius,h))
    profile+= [(RADIUS-.006,.005),(RADIUS-.002,.002),(RADIUS,-.003),
               (RADIUS,-.014),(RADIUS-.003,-.020),(RADIUS-.008,-.022)]
    profile+=list(zip(radius[::-1],h[::-1]-THICK))
    angle=np.arange(128)*2*np.pi/128
    rings=np.array([np.stack([r*np.cos(angle),r*np.sin(angle),a+angle*0],axis=1) for r,a in profile])
    plate=loft(rings@R0.T+C0,PLATE)
    # Strap bridge, with two feet embedded only into the inside of the bowl.
    path=np.array([[0,y,z] for y,z in [(-.112,.091),(-.112,.064),(-.110,.035),(-.10,.021),
                 (-.088,.016),(-.075,.016),(-.05,.016),(.05,.016),(.075,.016),(.088,.016),
                 (.10,.021),(.110,.035),(.112,.064),(.112,.091)]])
    tube_r=[.018,.016,.014,.013,.013,.015,.013,.013,.015,.013,.013,.014,.016,.018]
    grip=loft(tube(path,tube_r,[1,0,0],24)@R0.T+C0,GRIP)
    return plate+grip


def arm_rings():
    # Arclength coordinates on the pauldron, exposed elbow, bracer, wrist.
    ctr=np.array([[.15,.011,1.374],[.21,-.009,1.369],S0,[.280,-.079,1.319],
                  [.308,-.124,1.27],E0,[.319,-.216,1.192],[.283,-.255,1.168],
                  [.226,-.28,1.143],[.183,-.3,1.134]])
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(ctr,axis=0),axis=1))]
    a=np.linspace(0,arc[-1],58)
    path=PchipInterpolator(arc,ctr)(a)
    path=gaussian_filter1d(path,3,axis=0,mode="nearest")
    rad=PchipInterpolator(arc,[.060,.095,.102,.094,.084,.067,.062,.060,.044,.036])(a)
    rings=tube(path,rad,[1,0,-.44],40)
    return path,rings


def arm():
    _,rings=arm_rings()
    sleeve=loft(rings,ARM)
    t=np.linspace(-1.51,1.51,22)
    a=np.linspace(0,np.pi*2,36,endpoint=False)
    y=.061*np.sin(t)
    girth=np.cos(t)**.69*(1+.035*np.sin(180*y))
    hand=np.stack((.056*girth[:,None]*np.cos(a),y[:,None]+0*a,
                   .016-.049*girth[:,None]*np.sin(a)),axis=2)
    fist=loft(hand@R0.T+C0,FIST)
    bore=tube(np.array([[0,-.12,.016],[0,.12,.016]]),[.014,.014],[1,0,0],32)
    return (sleeve+fist)-loft(bore@R0.T+C0,HOLE)


def make():
    old=cut()
    limb=arm()
    body=old+limb
    plate=shield()
    for name,obj in (("limb",limb),("body",body),("shield",plate)):
        v,f,t=arrays(obj)
        mesh=trimesh.Trimesh(v,f,process=False)
        print(name,obj.status(),obj.genus(),len(obj.decompose()),len(v),mesh.is_volume,mesh.volume,
              np.unique(t//CUT,return_counts=True),flush=True)
        if not mesh.is_volume or len(obj.decompose())!=1:
            raise ValueError(name)
    print("Intersection volume", (body^plate).volume())
    v,f,t=arrays(body)
    p,h,g=arrays(plate)
    # Collapse microscopic boolean slivers that would merge on a 1 micron weld.
    def clean(x,y,ids):
        pairs=cKDTree(x).query_pairs(1.6e-5)
        for i,j in pairs:
            y[y==j]=i
        keep=(np.diff(np.sort(y,axis=1),axis=1)>0).all(axis=1)
        used,inv=np.unique(y[keep],return_inverse=True)
        tri=inv.reshape(-1,3)
        check=trimesh.Trimesh(x[used],tri,process=False)
        if not check.is_volume:raise ValueError("Invalid seam weld")
        return x[used],tri.astype(np.int32),ids[keep]
    v,f,t=clean(v,f,t)
    p,h,g=clean(p,h,g)
    np.savez(OUT/"parts.npz",v=np.vstack((v,p)),f=np.vstack((f,h+len(v))),types=np.r_[t,g],
             split=len(v),plate_start=len(f))
    slices(body+plate,"assembly.png")


if __name__=="__main__":
    make()
