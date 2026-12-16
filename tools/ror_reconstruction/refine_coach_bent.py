"""Curve the second chariot shafts to the measured width and play their observed tilt."""
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation
from dataclasses import replace
from refine_woodwork import path
from refine_stance import ease


def motion(info,obs):
    cams=np.load(obs/"cams.npy")
    shots=np.load(obs/"sides.npy",mmap_mode="r")
    y=np.arange(-116.,-19.,2)
    samples=info["sections"]
    width=np.interp(-y+83,[p["station"] for p in samples],[.5*p["width"] for p in samples])
    zfit=99.5+.0033*(y+48)**2
    z=cams[0,1,3]+.5*width-.8660254*zfit
    track=[]
    for d in (0,16):
        x=np.rint(cams[d,0,3]+cams[d,0,1]*y).astype(int)
        area=np.moveaxis(shots[d][:,:,x,:3],1,2).astype(float)
        r,g,b=area.transpose(3,0,1,2)
        wood=np.exp(-.5*((r-202)/65)**2-.5*((g-148)/60)**2-.5*((b-90)/51)**2)
        wood*=np.clip((r-g-16.)/27.,0.,1.)*np.clip((g-b-23.)/21.,0.,1.)
        a=ndi.uniform_filter1d(wood,5,axis=2)
        score=a-.34*(np.roll(a,-7,2)+np.roll(a,7,2))
        weight=score-.0022*(np.arange(168)-z[None,:,None])**2
        m=weight.argmax(2)
        track.append((cams[d,1,3]+.5*width-m)/.8660254)
    zz=np.stack(track)
    nz=zz.mean(0)
    # A single rotation about the underside of the deck per phase.
    # A symmetric rigid pair keeps its spacing without following each leg.
    dx=(100.-y)
    good=(abs(zz[0]-zz[1])<2.)&(y[None]<-28)&(y[None]>-115)
    ref=np.median(nz,axis=0)
    a=np.nanmedian(np.where(good,(ref-nz)/dx,np.nan),axis=1)
    angle=ndi.gaussian_filter1d(a-a.mean(),.7,mode="wrap")
    if not np.all(np.isfinite(angle)) or np.max(np.abs(angle))>.06:raise ValueError("Check tilt")
    start=nz-ref
    stats=[float(np.mean(abs(q[good]))) for q in (start,start+angle[:,None]*dx)]
    return angle,stats


def join(sk,angle):
    j=len(sk.names)
    pivot=np.array([0.,100.,53.])
    rot=Rotation.from_rotvec(angle[:,None]*[1.,0.,0.]).as_matrix()
    return replace(sk,names=sk.names+["Detail.Shafts"],parents=sk.parents+[0],
                   joints=np.vstack([sk.joints,pivot]),tips=np.vstack([sk.tips,pivot+[0.,-110.,45.]]),
                   world=np.concatenate([sk.world,rot[:,None]],axis=1),
                   pos=np.concatenate([sk.pos,np.tile(pivot,(len(angle),1,1))],axis=1)),j


def curve(widths):
    xx=np.asarray([[p["station"]-83,.5*p["width"]] for p in widths])
    controls=np.array([[10,26,103],[13,30,104.7],[18,33.8,105.8],[26,37.4,102.4],
                       [35,39.6,100.9],[45,40.5,100.2],[55,41.,100.5],[67,40.7,101.9],
                       [80,39.9,104.0],[95,38.5,108.1],[110,37.8,113.1],[122,36.65,117.]])
    mask=(controls[:,0]>=45)&(controls[:,0]<120)
    controls[mask,1]=np.interp(controls[mask,0],xx[:,0],xx[:,1])
    y=np.r_[10.,11.5,13.,15.,17.,19.,np.linspace(22.,122.,19)]
    x,z=PchipInterpolator(controls[:,0],controls[:,1:],axis=0)(y).T
    return np.column_stack([x,-y,z])


def parts(widths):
    c=curve(widths)
    return [path(c*[s,1.,1.],np.r_[2.68,2.77,2.9,np.full(len(c)-4,3.01),3.08]) for s in (-1,1)]


def sockets(v,tag,sk,j):
    out=v.copy()
    for i,s in enumerate((-1,1)):
        sub=np.flatnonzero(tag=="Hitch").reshape(2,98)[i]
        centres=v[sub[:-2]].reshape(8,12,3).mean(1)
        centres[4:]=np.array([[27.1,22.,76.],[24.8,11.4,97.],[23.25,-7.8,101.65],[25.62,-9.69,102.82]])*[s,1.,1.]
        p=path(centres,[2.74,2.7,2.7,1.96,1.95,1.96,2.14,2.68])
        out[sub[48:-2]]=p.vertices[48:-2]
        out[sub[-1]]=centres[-1]
        a=np.r_[np.repeat([0.,0.,0.,0.,.15,.42,1.,1.],12),0.,1.]
        sk.ids[sub]=[sk.names.index("Detail.Frame"),j,0,0]
        sk.weights[sub]=np.column_stack([1.-a,a,np.zeros((len(a),2))])
    return out


def corridor(xyz,tag):
    res=xyz.copy()
    x,y,z=xyz[...,tag=="Horse",:].transpose(2,0,1)
    # Cross-sections progressively flare from the narrow rear shoulder.
    w=np.interp(-y,[0.,9.,14.,20.,30.,50.,75.,106.,120.],[18.,20.,26.,30.,34.,35.,34.,32.,31.])
    where=100.+.0033*(y+48)**2
    taper=ease((y+154.)/23.)*ease((where-z+38.)/24.)*ease((z-where+38.)/24.)
    expected=w-13.
    off=(abs(x)-13.).clip(0.)
    res[...,tag=="Horse",0]=x+np.sign(x)*(np.tanh(off/expected)*expected-off)*taper
    return res