"""Resolve the last folds at the crossing phase using the exact Blender replay as a reference."""
import numpy as np
from plate_solid import settings,ramp
from plate_contacts import Kernels,hits

def tune(name,k):
    d=settings(name).dest
    part=np.load(d/'parts.npz')
    pose=dict(np.load(d/'posed.npz'))
    x=np.load(d/'blender.npy',mmap_mode='r')
    h=np.load(d/'collisions.npy')
    if not len(h):return
    f=part['f'];v=pose['rest'];q=pose['q']
    steps=len(x)//len(q)
    centre=v[f[h[:,1:]]].mean((0,1,2))
    t=np.unique((h[:,0,None]+np.arange(-steps*2,steps*2)).ravel()%len(x))
    dist=np.linalg.norm(v-centre,axis=1)
    ids=np.where(dist<.158)[0]
    tri=np.where((dist[f]<.158).all(1))[0]
    faces=np.searchsorted(ids,f[tri]).astype(np.int32)
    free=pose['bone'][ids]<2
    base=x[t][:,ids].astype(float)
    delta=q[:,ids]-v[ids]
    print('Local',name,len(h),centre,len(ids),flush=True)
    time=np.zeros(len(q))
    for sample in np.unique(h[:,0]):
        diff=abs(np.arange(len(q))-sample/steps)
        time=np.maximum(time,1.-ramp((np.minimum(diff,len(q)-diff)-.8)/2.8))
    w=(t%steps/steps)[:,None,None]
    for r in [.022,.042,.065,.09,.122]:
        mask=(dist[ids]<r)&free
        avg=np.mean(delta[:,mask],axis=1)
        alpha=(1-ramp((dist[ids]/r-.30)/.70))*free
        shift=(avg[:,None]-delta)*alpha[None,:,None]*time[:,None,None]
        for amount in [.075,.16,.29,.45,.6,.81,1.0]:
            diff=shift*amount
            new=base+(diff[t//steps]*(1-w)+diff[(t//steps+1)%len(q)]*w)
            if not len(hits(k,new,faces,1)):
                print('Relax',name,r,amount,np.linalg.norm(diff,axis=-1).max(),flush=True)
                q[:,ids]+=diff
                np.savez(d/'posed.npz',**pose)
                return
    print(name,'no sufficient local adjustment',flush=True)

def finish(names):
    k=Kernels()
    for name in names:tune(name,k)
