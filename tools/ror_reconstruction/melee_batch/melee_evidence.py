"""Visible support per face across the registered walk for axial weapon prompts and material clean-up."""
from melee_io import *
from refine_shield_fit import face_pass,visible
from refine_shield_geometry import unit
from concurrent.futures import ThreadPoolExecutor

origin=np.array([-.332,0,2.001])+np.array([.146,1,.367])*.875
axis=unit(np.array([.146,1,.367]))

def gather(n):
    s=geom(source(n))
    d=dest/n
    data=np.load(d/'sprites.npy',mmap_mode='r')
    a=load_views(n);basis=a['basis'];anchor=a['anchor'];scale=a['scale']
    lib=native(ROOT)
    q,f,uv,rgb,v=combine(s.items)
    buffers=face_pass(f)
    # Full-scene visibility avoids awarding votes to an occluded weapon.
    def part(b):
        hist=np.zeros((len(f),5),np.float64)
        for k,pos in enumerate(q):
            p=pos@basis[b].T/scale;p[:,:2]+=anchor
            ids=visible(lib,p,buffers,len(data[b,k]))
            ok=ids>=0
            src=data[b,k][ok]
            ind=ids[ok]
            hist[:,0]+=np.bincount(ind,minlength=len(f))
            opaque=src[:,3]>127
            ix=ind[opaque]
            hist[:,1]+=np.bincount(ix,minlength=len(f))
            for j in range(3):hist[:,2+j]+=np.bincount(ix,src[opaque,j],minlength=len(f))
        return hist.astype(np.float32)
    with ThreadPoolExecutor(5) as pool:h=np.stack(list(pool.map(part,range(32))))
    offsets=np.cumsum([0]+[len(o.f) for o in s.items.values()])
    np.savez(d/'support.npz',**{k:h[:,i:j] for k,i,j in zip(s.items,offsets,offsets[1:])})
    print('registered',n,h[:,:,1].sum(),flush=True)

def choose(n,s):
    data=np.load(dest/n/'weapon.npz')
    o=s.items['Driver']
    hist=np.load(dest/n/'support.npz')['Driver']
    mask=data['masks'].reshape(-1,len(o.f))
    x=o.v[o.f].mean(1)-origin
    r=np.linalg.norm(np.cross(x,axis),axis=1)
    t=x@axis
    selected=[]
    out=[]
    for sign in (-1,1):
        wanted=(t*sign>.081)&(r<np.where(t< -1.2,.085,.051))
        rep=hist[:,:,0].astype(float)
        evidence=hist[:,:,1]
        inter=(mask&wanted)@evidence.T
        union=(mask|wanted)@rep.T
        quality=(inter/np.maximum(union,1)).mean(1)
        mid=int(np.argmax(quality));use=mask[mid]&wanted
        out.append(dict(prompt=mid//3,candidate=mid%3,score=float(quality[mid]),coverage=float(use.sum()/wanted.sum()),
             useful_views=int(np.count_nonzero(inter[mid])),core_faces=int(use.sum())))
        selected.append(use)
    face=np.logical_or(*selected)
    idx=np.unique(o.f[face])
    (dest/n/'selection.json').write_text(json.dumps(out,indent=2))
    print(n,out,flush=True)
    return idx

if __name__=='__main__':
    for n in names:gather(n);choose(n,geom(source(n)))
