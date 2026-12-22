"""Solid shield shells and closed attachment geometry."""
import numpy as np
from plate_rank import Shape,SHAPES,unit,read_mesh
from refine_shield_geometry import loft,tube,arrays,solid,CUT,ARM,FIST,HOLE,PLATE,GRIP
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
import trimesh

def ramp(x):
    a=np.clip(x,0,1)
    return a*a*(3-2*a)

POSE={
 "broadsword":([.225,-.065,1.336],[.307,-.119,1.167]),
 "hoplite":([.195,-.074,1.337],[.34,-.169,1.096]),
 "phalanx":([.233,-.09,1.325],[.309,-.134,1.108]),
 "slinger":([.199,-.007,1.286],[.266,-.051,1.105]),
 "heavy_cavalry":([.214,-.161,1.97],[.328,-.252,1.775]),
}

def torso(a):
    # Height field in the character frame, extended past the complete rim.
    nm=a.name
    if a.sling:
        r=np.linspace(-.274,.274,47)
        x,z=np.meshgrid(r,r)
        edge=np.hypot(x/.24,z/.24)
        front=-.048+.12*ramp((edge-.95)/.18)
        pts=np.column_stack([x.ravel(),z.ravel(),front.ravel()])@a.r.T+a.c
        floor=pts+.55*a.r[:,2]
    else:
        mounted=nm=="heavy_cavalry"
        lo,hi,left={"broadsword":(.79,1.525,-.171),"hoplite":(.282,1.563,-.226),
                    "phalanx":(.366,1.578,-.219),"heavy_cavalry":(1.37,2.139,-.086)}[nm]
        x,z=np.meshgrid(np.linspace(left,.745,62),np.linspace(lo,hi,84))
        if mounted:
            x+=.222*ramp((1.765-z)/.164)*ramp((.650-x)/.736)
            front=PchipInterpolator([-.12,.015,.15,.247,.305,.412,.764],
                                    [-.641,-.493,-.323,-.208,-.111,-.092,.031])(x)
            front-=.26*ramp((1.59-z)/.20)
        elif nm=="hoplite":
            front=PchipInterpolator([-.25,-.155,-.05,.08,.19,.25,.32,.50,.75],
                                    [-.263,-.193,-.17,-.159,-.103,-.015,.083,.194,.226])(x)
            front-=.116*ramp((1.13-z)/.21)
        elif nm=="phalanx":
            front=PchipInterpolator([-.20,-.145,-.046,.06,.139,.24,.31,.50,.75],
                                    [-.266,-.194,-.181,-.167,-.121,-.051,.039,.194,.226])(x)
            front-=.022*ramp((.88-z)/.133)
        else:
            front=PchipInterpolator([-.205,-.116,0,.076,.156,.232,.31,.50,.75],
                                    [-.27,-.203,-.178,-.153,-.099,-.005,.074,.194,.226])(x)
        front-=.51*ramp((lo+.062-z)/.062)
        front-=.49*ramp((z-hi+.055)/.055)
        pts=np.column_stack([x.ravel(),front.ravel(),z.ravel()])
        floor=pts.copy()
        floor[:,1]=-1.89
        if mounted:
            floor[:,1]=np.minimum(-.799,pts[:,1]-.015)
    ny,nx=x.shape
    grid=np.arange(x.size).reshape(x.shape)
    i=grid[:-1,:-1].ravel()
    top=np.vstack([np.column_stack([i,i+1,i+nx]),np.column_stack([i+1,i+nx+1,i+nx])])
    rim=np.r_[grid[0,:-1],grid[:-1,-1],grid[-1,:0:-1],grid[:0:-1,0]]
    j=np.roll(rim,-1)
    h=x.size
    faces=np.vstack([top,top[:,::-1]+h,np.column_stack([j,rim,rim+h]),np.column_stack([j,rim+h,j+h])])
    verts=np.vstack([pts,floor])
    if nm=='heavy_cavalry':
        sides=[]
        prev=rim
        sections=[verts]
        for k in range(1,43):
            u=k/42.
            if k<42:
                sections.append(pts[rim]*(1-u)+floor[rim]*u)
                nxt=2*h+len(rim)*(k-1)+np.arange(len(rim))
            else:nxt=rim+h
            j=np.roll(prev,-1)
            sides.extend([np.column_stack([j,prev,nxt]),np.column_stack([j,nxt,np.roll(nxt,-1)])])
            prev=nxt
        verts=np.vstack(sections)
        faces=np.vstack([top,top[:,::-1]+h,*sides])
    if trimesh.Trimesh(verts,faces,process=False).volume<0:faces=faces[:,::-1]
    return solid(verts,faces,CUT)


def plate(a):
    theta=np.arange(128)*2*np.pi/128
    x,y=np.cos(theta),np.sin(theta)
    if a.rect:
        f=(abs(x)**10+abs(y)**10)**.1
        x,y=x/f,y/f
    elif a.name=='broadsword':
        f=np.cos(np.pi/10)/np.cos((theta+np.pi/10)%(2*np.pi/10)-np.pi/10)
        x,y=x*f,y*f
    rings=[]
    steps=np.r_[np.linspace(.025,.955,24),.976,.992,1,1,.993,.976,np.linspace(.955,.025,23)]
    t=a.th
    depth=np.r_[np.zeros(24),.002,0,-.004,.004-t,-t,.001-t,np.full(23,-t)]
    for i,(r,d) in enumerate(zip(steps,depth)):
        u,v=x*a.w*r,y*a.h*r
        edge,e=a.profile(u,v)
        if i>=27 and a.rect:e-=.037*np.exp(-((u/.086)**2+(v/.083)**2)*1.6)
        rings.append(np.column_stack([u,v,e+d]))
    shell=loft(np.array(rings)@a.r.T+a.c,PLATE)
    if a.sling:
        # Wooden buckler on the forearm. The two inner rails are fitted to the cuff.
        for j in [-1,1]:
            path=np.array([[j*.062,-.105,.008],[j*.062,-.101,-.016],[j*.062,-.083,-.031],
                           [j*.062,-.049,-.036],[j*.062,.049,-.036],[j*.062,.083,-.031],
                           [j*.062,.101,-.016],[j*.062,.105,.008]])
            shell+=loft(tube(path,[.010]*len(path),[1,0,0],16)@a.r.T+a.c,GRIP+1000*(j+1))
        return shell
    g=a.handle
    z=a.profile(0,.104)[1]-t+.009
    path=np.array([[0,y,d] for y,d in [(-.104,z),(-.104,z-.015),(-.102,g+.021),(-.096,g+.007),
                     (-.081,g),(-.067,g),(-.052,g),(.052,g),(.067,g),(.081,g),
                     (.096,g+.007),(.102,g+.021),(.104,z-.015),(.104,z)]])
    tube_r=[.016,.015,.014,.013,.013,.013,.012,.012,.013,.013,.013,.014,.015,.016]
    return shell+loft(tube(path,tube_r,[1,0,0],24)@a.r.T+a.c,GRIP)


def link(start,end,r0,r1,tag):
    length=np.linalg.norm(start-end)
    axis=unit(end-start)
    ref=np.eye(3)[np.argmin(abs(axis))]
    t=np.linspace(.09,np.pi*.5,7)
    sc=np.r_[-r0*np.cos(t),np.linspace(0,length,19)[1:-1],length+r1*np.cos(t[::-1])]
    radii=np.r_[r0*np.sin(t),np.linspace(r0,r1,19)[1:-1],r1*np.sin(t[::-1])]
    path=start+sc[:,None]*axis
    return loft(tube(path,radii,ref,36),tag)


def arm(a):
    S,E,H=a.S,a.E,a.H
    upper=link(S,E,.091,.064,ARM)
    fore=link(E+(H-E)*.015,H+(E-H)*.112,.065,.037,ARM+12000)
    t=np.linspace(-1.48,1.48,21)
    phase=np.linspace(0,np.pi*2,36,endpoint=False)
    y=.056*np.sin(t)
    girth=np.cos(t)**.68*(1+.035*np.sin(180*y))
    hand=np.stack((.051*girth[:,None]*np.cos(phase),y[:,None]+0*phase,
                   a.handle-.043*girth[:,None]*np.sin(phase)),axis=2)
    fist=loft(hand@a.r.T+a.c,FIST)
    bore=tube(np.array([[0,-.126,a.handle],[0,.126,a.handle]]),[.0133]*2,[1,0,0],32)
    return (upper+fore+fist)-loft(bore@a.r.T+a.c,HOLE)


def settings(nm):
    a=Shape(nm)
    a.S,a.E=np.array(POSE[nm])
    a.handle=a.s-a.th-.064
    a.H=a.c+a.r[:,2]*a.handle
    return a

def clean(x,y,ids):
    for eps in (1.45e-5,3.e-6,9.e-7,0):
        indices=np.arange(len(x))
        for i,j in cKDTree(x).query_pairs(eps):indices[j]=indices[i]
        t=indices[y]
        keep=(np.diff(np.sort(t,axis=1),axis=1)>0).all(axis=1)
        used,inv=np.unique(t[keep],return_inverse=True)
        tri=inv.reshape(-1,3)
        check=trimesh.Trimesh(x[used],tri,process=False)
        if check.is_volume and len(np.unique(x[used].round(6),axis=0))==len(used):
            return x[used],tri.astype(np.int32),ids[keep]
    raise ValueError("Invalid seam weld")


def refine_cap(v,f,t):
    # Split long triangles on the cut in pairs, keeping both incident faces conforming.
    for _ in range(120):
        edge=np.linalg.norm(v[f]-v[np.roll(f,-1,axis=1)],axis=-1)
        edge[t<CUT]=0
        if edge.max()<.026:break
        i,j=np.unravel_index(edge.argmax(),edge.shape)
        a,b=f[i,j],f[i,(j+1)%3]
        adj=np.where((f==a).any(1)&(f==b).any(1))[0]
        if len(adj)!=2:raise ValueError("Cut is not closed")
        c=len(v)
        v=np.vstack((v,(v[a]+v[b])*.5))
        second=[]
        for k in adj:
            tri=f[k]
            pos=next(i for i in range(3) if tri[i] in (a,b) and tri[(i+1)%3] in (a,b))
            left,right,last=np.roll(tri,-pos)
            f[k]=[left,c,last]
            second.append([c,right,last])
        f=np.vstack([f,np.array(second,dtype=np.int32)])
        t=np.r_[t,t[adj]]
    return v,f,t


def make(nm):
    a=settings(nm)
    v,n,f,*_=read_mesh(a.path)
    base,inv=np.unique(v,axis=0,return_inverse=True)
    obj=solid(base,inv.reshape(-1)[f])
    pieces=sorted((obj-torso(a)).decompose(),key=lambda m:-m.volume())
    keep=pieces[0]
    print(nm,"cut",[(p.num_tri(),round(p.volume(),5)) for p in pieces[:4]],flush=True)
    if not a.sling:keep=keep+arm(a)
    sh=plate(a)
    print("solids",len(keep.decompose()),len(sh.decompose()),"contact",round((keep^sh).volume(),7),flush=True)
    v,f,t=refine_cap(*clean(*arrays(keep)))
    p,h,g=clean(*arrays(sh))
    np.savez(a.dest/"parts.npz",v=np.vstack((v,p)),f=np.vstack((f,h+len(v))),types=np.r_[t,g],
             split=len(v),plate_start=len(f))
