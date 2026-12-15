"""Closed, independently selectable woodwork and painted shell in registered cart space."""
from dataclasses import dataclass
import numpy as np
import trimesh
from scipy.interpolate import PchipInterpolator


@dataclass(frozen=True)
class Cart:
    z:float
    width:float
    front:float
    tip:float
    shoulder:float
    end:float
    rear:float
    high:float
    low:float
    hub:float
    axle:float


CARTS={
    "chariot_archer":Cart(57.4,43.,18.,7.,42.,81.,81.,95.,90.,45.,53.7),
    "chariot":Cart(53.4,45.,32.,2.,64.,102.,129.,124.,103.,45.8,59.7),
    "scythed_chariot":Cart(52.8,56.,36.5,4.,67.,115.,130.,126.,108.,45.9,59.7)}


def checked(v,f):
    m=trimesh.Trimesh(np.asarray(v),np.asarray(f),process=False)
    if m.volume<0:m.invert()
    if not (m.is_volume and m.area_faces.min()>1.e-5 and m.unique_faces().all()):
        raise ValueError(f"Open part {m.is_volume}, minimum area {m.area_faces.min()}")
    return m


def rings(rows,paired=False):
    # The two ends use a fan with its own vertex so collinear edge runs remain valid.
    v=np.asarray(rows)
    n,m,_=v.shape
    f=[]
    for j in range(n-1):
        for i in range(m):
            a=j*m+i
            b=j*m+(i+1)%m
            f.extend([[a,b,b+m],[a,b+m,a+m]])
    if paired:
        # Match inside to outside at the same height, even at the curved ends.
        for j in range(m//2-1):
            a,b,c,d=j,j+1,m-2-j,m-1-j
            i=(n-1)*m
            f.extend([[a,c,b],[a,d,c],[i+a,i+b,i+c],[i+a,i+c,i+d]])
        return checked(v.reshape(-1,3),f)
    for i in range(m):
        a,b=(n-1)*m+i,(n-1)*m+(i+1)%m
        f.extend([[i,n*m,(i+1)%m],[a,b,n*m+1]])
    return checked(np.vstack([v.reshape(-1,3),v[0].mean(0),v[-1].mean(0)]),f)


def path(points,radius,sides=12):
    p=np.asarray(points,float)
    t=np.gradient(p,axis=0)
    t/=np.linalg.norm(t,axis=1,keepdims=True)
    ref=np.eye(3)[np.argmin(np.max(np.abs(t),axis=0))]
    u=np.cross(t,ref)
    u/=np.linalg.norm(u,axis=1,keepdims=True)
    v=np.cross(t,u)
    a=np.arange(sides)*np.pi*2/sides
    r=np.broadcast_to(radius,(len(p),))
    return rings(p[:,None]+r[:,None,None]*(np.cos(a)[None,:,None]*u[:,None]+np.sin(a)[None,:,None]*v[:,None]))


def arc(c,width,front,end):
    # The rear is open. The straight sides turn at an elliptical nose.
    s=np.linspace(-np.pi/2,np.pi/2,43)
    p=np.column_stack([np.sin(s)*width,c.shoulder-(c.shoulder-front)*np.cos(s)])
    h=np.linspace(c.shoulder,end,15)[1:]
    w=width-.61*((h-c.shoulder)/(end-c.shoulder))**2
    return np.vstack([np.column_stack([-w[::-1],h[::-1]]),p,np.column_stack([w,h])])


def deck(c):
    rows=[]
    for height,offset in [(-3.,.75),(-2.3,0.),(-.65,0.),(0.,.55)]:
        xy=arc(c,c.width-3.8-offset,c.front+3.8+offset,c.end-offset)
        rows.append(np.column_stack([xy,np.full(len(xy),c.z+height)]))
    return rings(rows)


def shell(c):
    # Each edge rolls back at the boarding step. Additional rings sample
    # the circular cut of the rear lip without pinching its inner surface.
    bottom=arc(c,c.width,c.front,c.rear)
    top=arc(c,c.width,c.tip,c.rear)
    q=np.clip((bottom[:,1]-c.shoulder)/(c.rear-c.shoulder),0.,1.)
    z=c.low+(c.high-c.low)*(1.-np.minimum(1.,np.abs(np.linspace(-1,1,len(q))))**1.05)
    z+=1.3*np.sin(2*np.pi*q)
    if c.rear==c.end:z[:]=c.high-(c.high-c.low)*np.abs(np.linspace(-1,1,len(q)))
    u=np.gradient(bottom,axis=0)
    normal=np.column_stack([u[:,1],-u[:,0]])
    normal/=np.linalg.norm(normal,axis=1,keepdims=True)
    sections=[]
    mid=[(.18,0.),(.34,0.),(.5,0.),(.66,0.),(.82,0.)] if c.rear!=c.end else []
    for h,edge in [(0.,-.35),(.024,.45),(.068,.45),(.093,0.),*mid,(.907,0.),(.94,.48),(.976,.48),(1.,-.35),
                   (1.,-2.7),(.976,-3.15),(.94,-3.15),(.906,-2.62),*[(1-t,-2.62) for t,_ in mid],(.093,-2.62),(.068,-3.15),(.024,-3.15),(0.,-2.7)]:
        xy=bottom*(1-h)+top*h+normal*edge
        rim=1.-np.sqrt(max(0.,1.-(2*h-1.)**2))
        xy[:,1]-=q**1.25*rim*(c.rear-c.end)
        if c.rear!=c.end:
            xy[:,0]*=1.+(.05 if c.width<50 else .038)*h**1.4
            if c.width>50:xy[:,1]+=q*(1.-h)**6*15.+(1.-q)*np.sin(np.pi*h)*1.5
            else:xy[:,1]+=6.4*np.sin(np.pi*h)*(1.-q)*np.clip(1.-np.abs(xy[:,0]/c.width)**6,0.,1.)
        sections.append(np.column_stack([xy,(c.z-3.)*(1-h)+z*h]))
    return rings(np.stack(sections,axis=1),paired=True)


def beam(x0,x1,y0,y1,z0,z1):
    m=trimesh.creation.box(extents=[x1-x0,y1-y0,z1-z0])
    m.apply_translation([(x0+x1)/2,(y0+y1)/2,(z0+z1)/2])
    return m


def chassis(name):
    c=CARTS[name]
    parts=[("Deck",deck(c)),("Body",shell(c))]
    shaft=path([[-c.axle,77.13,c.hub],[c.axle,77.13,c.hub]],min(3.,c.z-3.24-c.hub),20)
    parts.append(("Frame",shaft))
    # The axle seat links both longitudinal rails above the cylinder.
    # Place the transverse beam between the rails where the horse steps
    # close to the nose or where the central pole reaches the platform.
    parts.append(("Frame",beam(-c.width+.1,c.width-.1,74.07,80.3,c.hub+3.1,c.z-3.13)))
    if name=="chariot":
        parts.append(("Frame",beam(-c.width*.55,c.width*.55,c.front+.4,c.front+7.82,c.z-10.9,c.z-3.14)))
    else:
        half=c.width*.49-2.95
        front=36. if name=="chariot_archer" else 45.
        parts.append(("Frame",beam(-half,half,front,front+8.,c.z-10.1,c.z-3.14)))
    for sign in (-1,1):
        x=sign*(c.width*.49)
        for a,b in [(c.front+8.,73.9),(80.5,c.end-1.)]:
            if b-a>2.:
                parts.append(("Frame",beam(x-2.75,x+2.75,a,b,c.z-9.2,c.z-3.15)))
    return parts


def tow(name):
    """Two side rails on the single-horse vehicle, or one central pole on the pair."""
    if name=="scythed_chariot":
        q=np.array([[0,44,46.6],[0,28,47.3],[0,19,53],[0,13,64.],[0,8,79.],
                    [0,-1.,91.],[0,-13.6,94.]])
        return [("Frame",path(q,2.4))]
    archer=name=="chariot_archer"
    out=[]
    for side in (-1,1):
        if archer:
            q=np.array([[25.4,42,49.],[33,39,48.],[39,30,47.],[41,20,51.],
                        [46,7,63.],[48.,-7.,73.],[48.,-26.,79.],[48.,-53,89.],[50.8,-76.,95.],[50.8,-91.,99.]])
        else:
            q=np.array([[27.,46.,46.4],[34,40,47.],[38,31,53.],[38,27,64.],[36,21,79.],
                        [35.,10.,96.],[35.,-6.,102.],[37.,-12.,103.]])
        q[:,0]*=side
        out.append(("Frame",path(q,2.74)))
    return out


def ornaments():
    # Paired rear fittings with a broad face and metal edging, retained separately from the wall.
    from refine_cabin import loft
    def shape(rows):
        m=loft(rows,0,20,.61).to_mesh64()
        return checked(m.vert_properties,m.tri_verts)
    out=[]
    for s in (-1,1):
        # The two diagonal mounts sit between the painted panels and the wheels.
        # Each pair can be seen as one contour in profile and two in the rear view.
        rear=[(55.8,48.5,60.,3.7,5.),(60.,48.5,61.,4.7,8.2),(68.,48.5,63.,4.7,8.7),
              (87.,48.5,66.,4.7,9.0),(111.,48.5,76.,4.65,10.3),(128.,48.5,82.,4.7,10.3),
              (130.,48.5,83.,4.9,10.5),(131.7,48.5,84.,4.8,10.5),(132.,48.5,84.2,4.6,10.2)]
        front=[(52.5,48.5,47.,3.8,4.4),(57.,48.5,44.,4.45,7.),
               (66.,48.5,42.,4.6,8.3),(85.,48.5,34.,4.7,9.2),(100.,48.5,28.,4.7,10.2),
               (120.,48.5,20.,4.8,10.2),(131.,48.5,15.,4.9,10.5),
               (134.,48.5,14.,4.9,10.7),(135.,48.5,13.8,4.6,10.4)]
        for rows in [rear,front]:
            out.append(("Upright",shape([(z,s*x,y,a,b) for z,x,y,a,b in rows])))
        for d in (-1,1):
            p=np.array([[s*48.5,85.+d*5.2,133.7],[s*48.,88.+d*5.7,142.2],[s*48.,92.+d*6.2,151.6]])
            out.append(("Trim",path(p,[2.32,2.84,3.72],12)))
            p=np.array([[s*47.,13.5+d*5.1,136.],[s*42.,15.+d*5.1,148.],
                        [s*39.4,16.3+d*5.1,159.],[s*39.4,18.+d*5.1,165.],
                        [s*40.,12.+d*5.1,174.],[s*44.,1.+d*5.1,187.]])
            out.append(("Trim",path(p,[1.52,1.58,2.75,3.55,3.84,.67],10)))
    return out


def furnishings(name):
    if name!="chariot_archer":return tow(name)
    # The low panel has an open interval below the top rail. The two rear posts
    # stand outside the step. Long garments and hands stay inside the rails.
    out=[]
    control=np.array([[0,1.7,130.3],[17,2.1,130.3],[39,1.,129.8],[47,-.5,127.5],
                      [56.9,5.6,126.1],[56.9,26.,122.],[56.9,47.,123.],[56.9,59.,119.],
                      [56.9,68.,112.],[56.9,72.,95.]])
    ctrl=np.vstack([control[:0:-1]*[-1.,1.,1.],control])
    t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(ctrl,axis=0),axis=-1))]
    curve=PchipInterpolator(t,ctrl,axis=0)(np.linspace(0,t[-1],87))
    out.append(("Rail",path(curve,3.02,12)))
    for sign in (-1,1):
        out.append(("Rail",path([[sign*29,21,54.2],[sign*29,12,78],[sign*29,3.2,96],
                                 [sign*29,1.,126.3]],2.04)))
    return out+tow(name)+ornaments()


def personal_curve(index):
    """Continuous object-space trace across the hand. Both outer parts belong to the occupant."""
    from refine_opening_field import solid
    samples=np.array([[-12,-7,151,3.8],[-4,-13,149,3.3],[2,-17,143,3.1],[12,-24,135,2.8],
                      [22,-28,130,2.7],[30,-31,125,2.6],[40,-31,123,2.65],[50,-30,123,2.7],
                      [59,-32,120,2.7],[69,-35,117,2.42],[76,-39,112,1.98],[81.2,-46,107,1.03]])
    x=np.linspace(samples[0,0],65.,31)
    xyzr=PchipInterpolator(samples[:,0],samples,axis=0)(x)
    m=path(xyzr[:,:3],xyzr[:,3])
    return solid(m.vertices,m.faces,index)