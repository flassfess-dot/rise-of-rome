"""Preserve a fixed wooden profile while adjusting only the adjoining animated surface."""
import numpy as np
import torch

from refine_contours import gpu
from refine_correct import schedule
from refine_contact import detect
from refine_impact import at_times,penetration,sweep
from refine_pitch_fit import confirm


def local_adjust(mesh,sk,shape,allowed,hits,steps=128,margin=.034,iterations=140,rest=False):
    # The additional tick at exactly T is the static bind pose, evaluated without morphs.
    if len(hits)==0:return mesh,shape
    f=mesh.faces
    period=len(sk.world)*steps
    if hits[:,0].max()>period:raise ValueError("Check timestamps")
    valid=allowed[f[hits[:,1:]]].any((1,2))
    hits=hits[valid]
    if not len(hits):return mesh,shape
    # Cover some adjacent instants as well, including the transition across the loop.
    keys=np.unique(np.column_stack([hits[:,0],np.sort(hits[:,1:],axis=1)]),axis=0)
    take=keys[keys[:,0]!=period]
    samples=[keys]
    for gap in (1,max(1,steps//12),max(1,steps//4)):
        for sign in (-1,1):
            m=take.copy()
            m[:,0]=(m[:,0]+sign*gap)%period
            samples.append(m)
    samples=np.unique(np.vstack(samples),axis=0)
    times,which=np.unique(samples[:,0],return_inverse=True)
    cells=f[samples[:,1:]]
    ids=np.unique(cells)
    keep=allowed[ids]
    ix=np.searchsorted(ids,cells)
    field=at_times(sk,times%period,steps)
    T=(field[:,sk.ids[ids]]*sk.weights[ids][None,:,:,None,None]).sum(2)
    T[times==period]=np.eye(3,4)
    blend=schedule(len(sk.world),len(shape),steps)[times%period]
    blend[times==period]=0.
    weights=np.column_stack([np.ones(len(times)),blend])
    def tensor(q):return gpu(q,torch.float64)
    M=tensor(T)
    B=tensor(weights)
    fixed=tensor(np.concatenate([mesh.vertices[None,ids],shape[:,ids]]))
    d=torch.zeros_like(fixed,requires_grad=True)
    gate=tensor(np.broadcast_to(keep,(len(shape)+1,len(keep))))[...,None]
    if not rest:gate[0]=0.
    pairs=gpu(ix,torch.long)
    index=gpu(which,torch.long).reshape(-1)
    def pose(p):
        a=(B@p.flatten(1)).reshape(len(times),-1,3)
        return (M[...,:3]@a[...,None])[...,0]+M[...,3]
    def distance(x):
        # Sparse samples avoid a full time-by-triangle-pair tensor.
        sides=x[index[:,None,None],pairs].reshape(-1,6,3)
        cells=torch.arange(6,device=x.device).reshape(1,2,3)
        return penetration(sides,cells,in_plane=True)[:,0]
    opt=torch.optim.Adam([d],lr=.046)
    best=None
    for it in range(iterations+1):
        opt.param_groups[0]["lr"]=.006*(1.-.98*it/iterations)**1.37
        opt.zero_grad(set_to_none=True)
        off=d*gate
        gap=distance(pose(fixed+off))
        err=(margin-gap).relu()
        acc=off[1:].roll(1,0)+off[1:].roll(-1,0)-2.*off[1:]
        loss=err.square().sum()+.00015*off.square().sum()+.001*acc.square().sum()
        if it%10==0 or it==iterations:
            key=(int((gap<=0.).sum()),float(loss.detach()))
            if best is None or key<best[0]:best=(key,off.detach().cpu().numpy())
        if it==iterations:break
        loss.backward()
        opt.step()
    amount=best[1]
    print("displacement",best[0],np.max(np.abs(amount)),np.max(np.abs(amount[0])),flush=True)
    if not np.isfinite(amount).all():raise ValueError("Nonfinite offset")
    result=mesh.copy()
    result.vertices[ids]+=amount[0]
    q=shape.copy()
    q[:,ids]+=amount[1:]
    return result,q

def untangle(k,mesh,sk,shape,active,log=print,final=True):
    history=[]
    frame=sk.names.index("Detail.Frame")
    tri=gpu(mesh.faces,torch.int32)
    for steps,count in ([(2,7),(8,5),(32,4),(128,4)] if final else [(2,5),(8,4)]):
        for turn in range(count):
            hits=sweep(k,mesh,sk,shape,steps)
            if steps==128:
                hits,times,proof=confirm(mesh,sk,shape,hits,frame)
            rest=detect(k,gpu(mesh.vertices[None]),tri).cpu().numpy()
            if len(rest):
                pair=torch.as_tensor(mesh.faces[rest[:,1:]],dtype=torch.long)
                separation=penetration(torch.tensor(mesh.vertices,dtype=torch.float64)[None],pair,in_plane=True)[0]
                rest=rest[~(separation>.001).numpy()]
            rest[:,0]=steps*len(sk.world)
            def editable(p):
                return p[active[mesh.faces[p[:,1:]]].any((1,2))]
            rest=editable(rest)
            moving=editable(hits)
            rows=np.vstack([rest,moving])
            log("check",steps,turn,len(rest),len(moving),len(hits),flush=True)
            history.append([steps,turn,len(rest),len(moving),len(hits)])
            if not len(rows):break
            if len(rows)>12000:raise ValueError("Check fittings")
            mesh,shape=local_adjust(mesh,sk,shape,active,rows,steps=steps,rest=bool(len(rest)),
                    margin=.012 if turn<3 else .007,iterations=105)
        else:
            if steps==128:raise ValueError("Persistent contact")
    if final:
        if len(hits) or len(rest):raise ValueError("Check unresolved contacts")
        return mesh,shape,history,times,proof
    return mesh,shape,history,[],None