"""Adapt the motion around detected folds, leaving the rigid part untouched."""
import json
import numpy as np
from plate_solid import SHAPES,settings,ramp,CUT
from plate_contacts import Kernels,hits
from scipy.spatial import cKDTree


def count(k,q,faces,times,steps):
    # Evaluate just the affected pose intervals, using all triangles near the patch.
    p=times//steps
    w=(times%steps)[:,None,None]/steps
    u=q[p]*(1-w)+q[(p+1)%len(q)]*w
    return hits(k,u,faces,1)

def adjust(k,name,steps=3,passes=15):
    cfg=settings(name)
    m=np.load(cfg.dest/'parts.npz')
    pose=dict(np.load(cfg.dest/'posed.npz'))
    v,f,t=m['v'],m['f'],m['types']//CUT
    q=pose['q']
    fixed=pose['bone']>=2
    if cfg.sling:fixed=pose['near']<.027
    def overlaps(q):
        return hits(k,q,f,steps)
    h=overlaps(q)
    print(name,len(h),'initial',flush=True)
    records=[]
    blocked=[]
    for it in range(passes):
        if not len(h):break
        z=v[f[h[:,1:]]].mean((1,2))
        density=cKDTree(z).query_ball_point(z,.042,return_length=True)
        for pos in blocked:density[np.linalg.norm(z-pos,axis=1)<.021]=0
        if not density.max():break
        cen=z[np.argmax(density)]
        close=np.linalg.norm(z-cen,axis=1)
        cen=z[close<.033].mean(0)
        dd=np.linalg.norm(v-cen,axis=1)
        bad=np.unique(h[close<.057,0])
        times=np.unique(((bad[:,None]+np.arange(-2,3))%(len(q)*steps)).ravel())
        mask=dd<.28
        ids=np.where(mask)[0]
        tri=np.where(mask[f].all(1))[0]
        faces=np.searchsorted(ids,f[tri]).astype(np.int32)
        start=count(k,q[:,ids],faces,times,steps)
        best=len(start)
        goal=None
        if not best:
            blocked.append(cen)
            continue
        for radius in (.035,.059,.095,.15,.235):
            select=ids[(dd[ids]<radius)&(~fixed[ids])]
            if len(select)<4:continue
            base=v[select]
            avg=base.mean(0)
            x=q[:,select]; m0=x.mean(1)
            M=(x-m0[:,None]).transpose(0,2,1)@(base-avg)
            U,_,V=np.linalg.svd(M)
            U[:,:,2]*=np.linalg.det(U@V)[:,None]
            ideal=(base-avg)@(U@V).transpose(0,2,1)+m0[:,None]
            alpha=1-ramp((dd[select]/radius-.32)/.68)
            dxyz=(ideal-x)*alpha[None,:,None]
            region=np.searchsorted(ids,select)
            temp=q[:,ids].copy()
            for strength in (.52,1.):
                temp[:,region]=x+strength*dxyz
                err=len(count(k,temp,faces,times,steps))
                if err<best:
                    best=err
                    goal=(select,temp[:,region].copy(),radius,strength)
                if not best:break
            if not best:break
        if goal:
            subset,values,radius,strength=goal
            before=q[:,subset].copy()
            q[:,subset]=values
            alt=overlaps(q)
            if len(alt)<len(h):
                h=alt
                records.append([cen.tolist(),radius,strength,len(h)])
            else:
                q[:,subset]=before
                blocked.append(cen)
        else:blocked.append(cen)
    print(name,len(h),"final",len(records),"changes",flush=True)
    pose["q"]=q
    np.savez(cfg.dest/'posed.npz',**pose)
    np.save(cfg.dest/'hit.npy',h)
    if records:
        with (cfg.dest/'tuning.jsonl').open('a') as stream:
            for info in records:stream.write(json.dumps(info)+'\n')

def run(names=SHAPES,steps=3):
    k=Kernels()
    for name in names:adjust(k,name,steps)
