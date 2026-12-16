"""Rebuild the chariot's independent shaft pair using the separated gauge and side tracks."""
import argparse
import numpy as np
import torch
import trimesh

from night_worker import save,sha
from refine_action_bundle import checked
from refine_cart_views import Kernels,light,gpu
from refine_coach_panel import windows
from refine_coach_fix import untangle
from refine_fit import Skin
from refine_pitch_fit import evaluate
import refine_coach_bent as bent
from refine_source import output_folder
from refine_stance import ease
from refine_subframe import affine
from refine_waist_sources import UNITS
from refine_waist_track import mesh_data
from refine_woodwork import path


def rail(side,width):
    y=np.linspace(-8.1,-120.,25)
    z=70.05-.391*y
    x=np.full(len(y),width)
    r=np.r_[3.1,3.2,np.linspace(3.13,3.2,20),3.25,3.56,3.3]
    return path(np.column_stack([x*side,y,z]),r)


def fixture(v,tag,width):
    result=v.copy()
    for j,s in enumerate((-1,1)):
        sub=np.flatnonzero(tag=="Hitch").reshape(2,122)[j]
        # Replace the flexible stub with the observed bent end below the raised pole.
        a=v[sub[:-2]].reshape(-1,12,3).mean(1)
        a[5:]=np.array([[39.2,6.3,63.3],[38.3,1.9,67.],[width+.4,-.8,70.],
                        [width,-3.6,71.4],[width,-7.63,72.97]])*[s,1.,1.]
        r=np.linalg.norm(v[sub[:-2]].reshape(-1,12,3)-v[sub[:-2]].reshape(-1,12,3).mean(1)[:,None],axis=2).mean(1)
        r[5:]=[4.,3.7,3.46,3.28,3.2]
        result[sub[48:-2]]=path(a,r).vertices[48:-2]
        result[sub[-1]]=a[-1]
        sub=np.flatnonzero(tag=="Brace").reshape(2,110)[j]
        mat=v[sub[:-2]].reshape(-1,12,3)
        b=mat.mean(1)
        r=np.linalg.norm(mat-b[:,None],axis=2).mean(1)
        b[:6]=np.array([[width+1.6,-20,81.5],[width+2.5,-17.9,85],[width+2.9,-15.3,87.8],[width+2.8,-13,92.3],[39,-10.9,97.3],[36.6,-11.4,102.]])*[s,1.,1.]
        result[sub[:-14]]=path(b,r).vertices[:-14]
        result[sub[-2]]=b[0]
    return result


def corridor(xyz,tag):
    res=xyz.copy()
    x,y,z=xyz[...,tag=="Horse",:].transpose(2,0,1)
    q=z-(70.-y*.391)
    taper=ease((y+151.)/21.)*ease((q+35.)/27.)*ease((35.-q)/27.)
    offset=-np.sign(x)*(abs(x)-20.).clip(0.)*.685
    res[...,tag=="Horse",0]=x+offset*taper
    return res


def pose(v,tag,sk,pack,q,adjust):
    # Solve all existing corrections in bone-local coordinates. The deck,
    # wheel and driver are excluded. There are no additional pose keys.
    frame=affine(sk,1)
    orig=evaluate(frame,gpu(v),gpu(pack["weights"]),gpu(q)).cpu().numpy()
    aimed=adjust(np.concatenate([v[None],orig]),tag)
    selected=(np.abs(aimed[0]-v)>1.e-6).any(1)|np.any(abs(aimed[1:]-orig)>1.e-6,axis=(0,2))
    dv=aimed[0,selected]-v[selected]
    mov=aimed[1:,selected]-orig[:,selected]
    local=np.linalg.solve(frame[:,:,:,0:3].cpu().numpy()[:,selected].astype(float),mov[...,None])[...,0]
    coef=np.linalg.pinv(pack["weights"])@(local-dv).reshape(45,-1)
    v[selected]+=dv
    q[:,selected]+=coef.reshape(len(q),-1,3)
    return v,q


def length(obs):
    data=checked(obs,"data.json")
    widths=[row["width"] for row in data["sections"]]
    if len(widths)<30 or np.ptp(widths)>1.:raise ValueError("Check parallel shafts")
    return round(np.median(widths)*10.)/20.


def terminal(side,y=-118.,rise=9.,reach=54.,depth=3.,base=40.5):
    x=base+(reach-base)*np.array([0.,.16,.33,.51,.67,.77,.89,1.])
    height=70.05-.391*y
    z=height+rise*np.array([0.,.055,.23,.55,.83,.94,1.,1.])
    stations=y+depth*np.array([0.,0.,.07,.2,.4,.55,.78,1.])
    return path(np.column_stack([x*side,stations,z]),[2.62,2.38,1.91,1.84,1.9,3.08,3.34,2.42])


def opening(v,f,tag,profile):
    if profile=="wide":return windows(v,f,tag,[(18,52)],94.,14.)
    if profile=="old":return windows(v,f,tag,[(18,28),(42,52)],94.,14.)
    if profile!="oval":raise ValueError("Check opening profile")
    station=abs(np.arange(21,50)-35.)
    lip=np.interp(station,[0,3,7,10,12,13,14],[16.,17.,19.,20.,21.,23.,27.])
    lower=np.interp(station,[0,5,8,11,13,14],[92.,92.,92.,92.,94.,99.])
    return windows(v,f,tag,[(21,49)],lower,lip)


def build(src,obs,dest,final,tips,profile):
    checked(src,"result.json")
    archer=src.name==UNITS[0]
    evidence=checked(obs,"data.json")
    pack,tag,f,_=mesh_data(src)
    v=pack['base']
    sk=Skin.load(src/"skin.npz")
    j=sk.names.index("Detail.Frame")
    fixed=np.isin(tag,["Hitch","Brace"])
    q=pack["shape"].copy()
    q[:,fixed]=0.
    if archer:
        width=length(obs)
        sk.ids[fixed]=j
        sk.weights[fixed]=[1.,0.,0.,0.]
        mods,q=pose(fixture(v,tag,width),tag,sk,pack,q,corridor)
        panel=opening(mods,f,tag,profile)
        parts=[rail(s,width) for s in (-1,1)]
        if tips:parts.extend(terminal(s) for s in (-1,1))
        vv=panel.v
        tr=panel.f
        motion=None
    else:
        width=evidence["sections"]
        angle,motion=bent.motion(evidence,obs)
        sk,j=bent.join(sk,angle)
        vv,q=pose(bent.sockets(v,tag,sk,j),tag,sk,pack,q,bent.corridor)
        tr=f
        parts=bent.parts(width)
    roles=np.r_[tag,np.full(len(vv)-len(tag),"Body")]
    for body in parts:
        tr=np.vstack([tr,len(vv)+body.faces])
        vv=np.vstack([vv,body.vertices])
        roles=np.r_[roles,np.full(len(body.vertices),"Shaft")]
    mesh=trimesh.Trimesh(vv,tr,process=False)
    if not mesh.is_volume:raise ValueError("Check structure")
    extra=len(vv)-len(v)
    sk.ids=np.vstack([sk.ids,np.full((extra,4),j,dtype=sk.ids.dtype)])
    sk.weights=np.vstack([sk.weights,np.tile(np.array([[1.,0.,0.,0.]],sk.weights.dtype),(extra,1))])
    q=np.pad(q,((0,0),(0,extra),(0,0)))
    # Check that both the connector and the diagonal support actually meet the timber.
    measurements=[]
    mounts=[("Hitch",122,True),("Brace",110,False)] if archer else [("Hitch",98,True)]
    for i,side in enumerate(parts[:2]):
        for kind,n,tail in mounts:
            indices=np.flatnonzero(tag==kind).reshape(2,n)[i]
            end=indices[-14:-2] if tail else indices[:12]
            samples=np.r_[end,indices[-1 if tail else -2]]
            d=trimesh.proximity.closest_point_naive(side,vv[samples])[1].min()
            measurements.append(float(d))
    if len(parts)>2:
        for i,m in enumerate(parts[2:]):
            d=trimesh.proximity.closest_point_naive(parts[i],m.vertices[:12])[1].min()
            measurements.append(float(d))
    print(src.name,width if archer else motion,measurements,flush=True)
    if min(measurements)<=.01 or max(measurements)>=1.:raise ValueError("Check sockets")
    mask=(roles=="Horse")&(vv[:,1]>-182.)&(vv[:,2]>22.)
    mesh,q,history,check,proof=untangle(Kernels(),mesh,sk,q,mask,final=final)
    xyz=evaluate(affine(sk,1),gpu(mesh.vertices),gpu(pack["weights"]),gpu(q)).cpu().numpy()
    same=~fixed&(tag!="Horse")
    if abs(xyz[:,:len(v)][:,same]-pack["points"][:,same]).max()>.001:raise ValueError("Driver shifted")
    dest.mkdir(exist_ok=False,parents=True)
    sk.save(dest/"skin.npz")
    np.savez(dest/"surface.npz",v=mesh.vertices,f=mesh.faces)
    np.savez(dest/"parts.npz",tag=roles)
    np.savez(dest/"correction.npz",base=mesh.vertices,points=xyz,shape=q,weights=pack["weights"],scale=pack["scale"])
    save(dest/"fit.json",dict(source=sha(src/"result.json"),obs=sha(obs/"data.json"),width=width,clearance=measurements,
         through=archer,profile=profile,ends=len(parts)>2,motion=motion,history=history,verify=check,proof=proof,final=final,files={p.name:sha(p) for p in dest.iterdir()}))
    print("ready",dest,len(check),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("src","observations","output"):parser.add_argument(arg)
    parser.add_argument("--draft",action="store_true")
    parser.add_argument("--unit",choices=UNITS[:2],default=UNITS[0])
    parser.add_argument("--ends",action="store_true")
    parser.add_argument("--profile",choices=["wide","oval"],default="wide")
    args=parser.parse_args()
    light()
    build(*(output_folder(path,args.unit) for path in (args.src,args.observations,args.output)),not args.draft,args.ends,args.profile)