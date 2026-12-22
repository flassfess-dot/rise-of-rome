"""Audit trajectories sampled from the Blender reimport, including closing intervals."""
import json
import numpy as np
from plate_solid import SHAPES,settings,ramp,CUT
from plate_contacts import Kernels,hits
from night_worker import sha
from rig_gltf import read_glb,accessor

def rigid_error(rest,points,indices):
    p=rest[indices].astype(float)
    q=points[:,indices].astype(float)
    a=p-p.mean(0)
    b=q-q.mean(1)[:,None]
    u,_,v=np.linalg.svd(a.T@b)
    if not (np.linalg.det(u@v)>.999).all():raise ValueError("Rigid frame flipped")
    return float(np.linalg.norm(a@(u@v)-b,axis=2).max())

def audit(k,name):
    a=settings(name)
    d=a.dest
    m=np.load(d/'parts.npz')
    pose=np.load(d/'posed.npz')
    r=json.loads((d/'replay.json').read_text())
    v,f,t=m['v'],m['f'],m['types']//CUT
    x=np.load(d/'blender.npy',mmap_mode='r')
    split=int(m['split'])
    plate=np.arange(split,len(v))
    hand=np.unique(f[(t==3)|(t==4)])
    tg,raw=read_glb(d/'walk.glb')
    prim=tg['meshes'][0]['primitives'][0]
    attr=prim['attributes']
    chosen=np.load(d/'uv.npz')['ids']>=split
    joints=accessor(tg,raw,attr['JOINTS_0'])[chosen,0]
    weights=accessor(tg,raw,attr['WEIGHTS_0'])[chosen,0]
    if not np.all((joints==len(tg['skins'][0]['joints'])-1)&(weights==1)):
        raise ValueError('Shield influenced by body')
    for morph in prim['targets']:
        if accessor(tg,raw,morph['POSITION'])[chosen].any():raise ValueError('Shield morph')
    results=[]
    errors=[]
    handle=np.unique(f[t==7])
    if a.sling:
        xyz=(v[:split]-a.c)@a.r
        shell=a.profile(xyz[:,0],xyz[:,1])[0]
        hand=np.where((shell<.7)&(xyz[:,2]>-.064))[0]
    for i in range(0,len(x),30):
        q=x[i:i+30]
        h=hits(k,q,f,1)
        h[:,0]+=i
        results.append(h)
        errors.append([rigid_error(v,q,plate[::6]),rigid_error(v,q,np.r_[hand,handle])])
    hit=np.vstack(results)
    r['crossing_pairs']=np.bincount(hit[:,0],minlength=len(x)).tolist()
    r['shield_crossings']=int(((hit[:,1:]>=m['plate_start']).sum(1)==1).sum())
    r['pairs']=len(hit)
    r['shield_rigid_error_m'],r['grip_deviation_m']=np.max(errors,axis=0).tolist()
    r['hand_samples']=len(hand)
    r['source']=sha(a.path)
    r['candidate']=sha(d/'walk.glb')
    np.save(d/'collisions.npy',hit)
    (d/'geometry.json').write_text(json.dumps(r,indent=2))
    print(name,len(hit),r['shield_crossings'],r['shield_rigid_error_m'],r['grip_deviation_m'],r['hand_samples'],flush=True)
    for i,j in np.unique(t[hit[:,1:]],axis=0):
        g=hit[(t[hit[:,1:]]==[i,j]).all(1)]
        print(i,j,len(g),'time',np.unique(g[:,0])[:6],'mean',v[f[g[:,1:]]].mean((0,1,2)).round(4),flush=True)

def check(names=SHAPES):
    k=Kernels()
    for name in names:audit(k,name)
