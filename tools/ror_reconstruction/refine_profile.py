"""Fit one smooth, rigid cross-section to the original pixel observations."""
import numpy as np
from scipy import ndimage as ndi
import torch

from refine_contours import gpu


def observations(seq,track,world,ring):
    cameras=np.stack([seq.orbit.basis(d,30)[:2] for d in range(32)])
    records=[]
    for phase,path in enumerate(track):
        for d,frame in enumerate(seq.masks(phase)>127):
            a,b=path@cameras[d].T+seq.orbit.anchor
            delta=b-a
            length=np.linalg.norm(delta)
            if length<25:continue
            axis=delta/length
            # Keep the same independently measured, unoccluded strip as the evaluator.
            x0,y0=np.maximum(0,np.floor(np.minimum(a,b)-8).astype(int))
            x1,y1=np.minimum(frame.shape[::-1],np.ceil(np.maximum(a,b)+9).astype(int))
            crop=frame[y0:y1,x0:x1]
            wide=ndi.binary_opening(crop,structure=np.ones((3,3)))
            y,x=np.where(~ndi.maximum_filter(wide,size=5))
            x+=x0
            y+=y0
            u,v=x-a[0],y-a[1]
            along=u*axis[0]+v*axis[1]
            across=u*axis[1]-v*axis[0]
            take=(np.abs(across)<1.9)&(along>3)&(along<length-3)
            if not np.any(take):continue
            along,across=along[take]/length,across[take]
            target=frame[y[take],x[take]]
            normal=np.array([axis[1],-axis[0]])@cameras[d]@world[phase]
            projected=ring@normal
            records.append(np.column_stack([along,abs(across),target,np.sign(across[:,None])*projected]))
    if not records:raise ValueError("No visible line samples")
    return np.vstack(records)


def fit(samples,knots=8,steps=145):
    # The supporting vertex of the rotated section determines the pixel edge.
    data=gpu(samples)
    slot=data[:,0]*(knots-1)
    left=slot.long().clamp(0,knots-2)
    fraction=(slot-left)[:,None]
    target=data[:,2]>0
    count=int(target.sum().item())
    if not count:raise ValueError("No foreground samples")
    raw=torch.zeros((knots,data.shape[1]-3),device="cuda",requires_grad=True)
    opt=torch.optim.Adam([raw],lr=.055)
    best=None
    for it in range(steps+1):
        radius=1.+.115*raw.tanh()
        scale=radius[left]*(1.-fraction)+radius[left+1]*fraction
        signed=(data[:,3:]*scale).amax(1)-data[:,1]
        if it%3==0 or it==steps:
            with torch.no_grad():
                hit=int((target&(signed>=0)).sum().item())
                union=int((target|(signed>=0)).sum().item())
                recall=hit/count
                iou=hit/union
                if it==0:
                    baseline=(hit,iou)
                if hit>=baseline[0] and iou>=baseline[1]:
                    score=iou+.55*recall
                    if best is None or score>best[0]:
                        best=(score,radius.detach().cpu().numpy(),it,hit,iou)
        if it==steps:break
        phase=it/max(steps,1)
        smooth=.047*(1.-phase)+.004
        weight=torch.where(target,1.30,1.)
        error=torch.sigmoid(torch.where(target,-signed,signed)/smooth)
        loss=(weight*error).mean()+.04*(radius-1).square().mean()
        bend=radius.roll(1,1)+radius.roll(-1,1)-2*radius
        loss=loss+.035*bend.square().mean()+.065*torch.diff(radius,dim=0).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.param_groups[0]["lr"]=.055*(1.-.94*phase)
        opt.step()
    _,shape,it,hit,iou=best
    return shape,dict(samples=len(samples),pixels=count,initial_hits=baseline[0],initial_iou=baseline[1],
                      hits=hit,iou=iou,iteration=it)


def apply_profile(mesh,skin,line,seq):
    j=skin.names.index("Detail.01")
    indices=np.flatnonzero(skin.ids[:,0]==j)
    if not np.array_equal(indices,np.arange(indices[0],len(mesh.vertices))):
        raise ValueError("Unexpected line ordering")
    rings=indices[:-2].reshape(-1,12)
    start,end=mesh.vertices[-2:]
    centers=np.linspace(start,end,len(rings))
    radial=mesh.vertices[rings]-centers[:,None]
    if not np.allclose(radial,radial[0],rtol=0.,atol=.0002):
        raise ValueError("Expected the initial constant section")
    samples=observations(seq,line["paths"],skin.world[:,j],radial[0])
    if int(samples[:,2].sum())!=line["before"]["pixels"]:
        raise ValueError("Visible strip differs from registered reference")
    shape,report=fit(samples)
    u=np.linspace(0,len(shape)-1,len(rings))
    scale=np.column_stack([np.interp(u,np.arange(len(shape)),s) for s in shape.T])
    out=mesh.copy()
    out.vertices[rings]=centers[:,None]+radial*scale[:,:,None]
    if not out.is_volume or (out.face_normals*mesh.face_normals).sum(1).min()<.65:
        raise ValueError("Unstable profile")
    report.update(scale=shape.tolist(),max_change_px=float(np.linalg.norm(out.vertices-mesh.vertices,axis=1).max()))
    return out,report