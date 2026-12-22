"""Preserve shin motion outside the cut and stabilize skin drivers across narrow welds."""
import numpy as np
from plate_solid import read_mesh,settings,ramp,unit
from plate_contacts import Kernels,hits

def leg(a,pose,part):
    v=part['v']
    f=part['f']
    old=np.load(a.dest/'observed.npz')['q']
    raw=read_mesh(a.path)[0]
    x,y,z=v.T
    valid=(x>.042)&(z>.185)&(z<.405)&(np.arange(len(v))<part['split'])
    valid&=np.linalg.norm(v-raw[pose['nearest']],axis=1)<1.e-6
    centre=v[valid].mean(0)
    rest=v[valid]-centre
    observed=old[:,pose['nearest'][valid]]
    mid=observed.mean(1)
    u,_,vt=np.linalg.svd(rest.T@(observed-mid[:,None]))
    u[:,:,2]*=np.linalg.det(u@vt)[:,None]
    r=u@vt
    p=pose['q']
    mask=(x>-.01)&(z<.78)&(np.arange(len(v))<part['split'])
    joints=pose['nearest'][mask]
    rigid=(v[mask]-centre)@r+mid[:,None]
    fit=old[:,joints]+(v[mask]-raw[joints])
    D=np.linalg.norm(v[mask]-raw[joints],axis=1)
    weight=(1-ramp((z[mask]-.235)/.17))*(D<1.e-6)
    rigid+=weight[None,:,None]*(fit-rigid)
    result=[]
    model=Kernels()
    sel=(v[f,2].min(1)<.86)
    for blend in (.215,.172,.31):
        alpha=ramp((.415+blend-z[mask])/blend)*ramp((x[mask]+.008)/.068)
        for frac in [1.,.94]:
            candidate=p.copy()
            candidate[:,mask]+=alpha[None,:,None]*(rigid-p[:,mask])*frac
            h=hits(model,candidate,f[sel],4)
            count=int(((h[:,1:]>=sel[:int(part['plate_start'])].sum()).sum(1)==1).sum())
            print('Shin',blend,frac,len(h),count,flush=True)
            result.append((len(h)+count*2,-frac,blend,candidate))
            if not len(h):break
        if not len(h):break
    err,neg,_,q=min(result,key=lambda entry:entry[:2])
    pose['q']=q
    pose['near'][mask&(z<.618)]=0

def drivers(name,reset=False):
    a=settings(name)
    d=a.dest
    m=np.load(d/'parts.npz')
    q=d/'posed.npz'
    if reset or not (d/'regular.npz').exists():
        np.savez(d/'regular.npz',**dict(np.load(q)))
    p=dict(np.load(d/'regular.npz'))
    v=p['rest']
    f=m['f']
    # Select one interpolation frame on each side of the very short CSG edges.
    if name=='hoplite':
        # The curved hand / wrist union produces one minute contact at the seam.
        # Relax the narrow triangles towards the immediate connected neighbours.
        centre=np.array([.24091,-.38944,.94125])
        ids=np.where(np.linalg.norm(v-centre,axis=1)<.00014)[0]
        for j in ids:
            nbr=np.unique(f[(f==j).any(1)])
            target=v[nbr].mean(0)
            move=(target-v[j])*.075
            v[j]+=move
            p['q'][:,j]+=p['rots'][:,2]@move
    if name=='slinger':
        zone=(np.linalg.norm(v-[.229,.097,1.161],axis=1)<.057)
        p['bone'][zone]=2
    if name=='heavy_cavalry':
        zone=np.linalg.norm(v-[.266,-.12,1.863],axis=1)<.085
        p['bone'][zone]=0
    if name=='phalanx':
        leg(a,p,m)
    # Round-off in float32 may flatten tiny cut slivers. Move only their interior
    # edge sample along a neighboring tangent, preserving all vertex indices.
    a0,b,c=v.astype(np.float32)[f].transpose(1,0,2)
    bad=np.where(np.linalg.norm(np.cross(b-a0,c-a0),axis=1)<2.1e-12)[0]
    for i in bad:
        tri=f[i]
        a0,b,c=v[tri]
        j=tri[np.argmin(np.linalg.norm(v[tri]-v[tri].mean(0),axis=1))]
        adjacent=np.where((f==j).any(1))[0]
        tri3=v[f[adjacent]]
        n=unit(np.cross(tri3[:,1]-tri3[:,0],tri3[:,2]-tri3[:,0]).sum(0))
        edge=v[tri[tri!=j]]
        v[j]+=unit(np.cross(n,edge[1]-edge[0]))*.00000062
    np.savez(q,**p)
