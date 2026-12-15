"""Preserve local UV charts while relieving a crease with the existing skin."""
from dataclasses import replace
import numpy as np
import torch

from refine_contact import detect
from refine_contours import gpu
from refine_subframe import subposes


def alternate(pair):
    """Turn the shared edge of two consistently wound triangles."""
    first,second=np.asarray(pair)
    if len(set(first)|set(second))!=4 or min(len(set(first)),len(set(second)))<3:
        raise ValueError("Expected distinct adjacent faces")
    for a,b,c in zip(first,np.roll(first,-1),np.roll(first,-2)):
        for y,x,z in zip(second,np.roll(second,-1),np.roll(second,-2)):
            if (a,b)==(x,y):return np.array([[a,z,c],[b,c,z]])
    raise ValueError("Mismatched winding")


def retriangulate(mesh,diagonals):
    result=mesh.copy()
    faces=np.array(mesh.faces)
    used=set()
    swaps=[]
    for i,j in diagonals:
        if min(i,j)<0 or max(i,j)>=len(faces) or used.intersection((i,j)):
            raise ValueError("Invalid or overlapping replacement")
        old=faces[[i,j]]
        new=alternate(old)
        a,b,c=mesh.vertices[new].transpose(1,0,2)
        if (np.cross(b-a,c-a)@mesh.face_normals[[i,j]].sum(0)<=0.).any():
            raise ValueError("Inverted surface")
        faces[[i,j]]=new
        used.update((i,j))
        swaps.append([old.tolist(),new.tolist()])
    result.faces=faces
    if (not result.is_volume or result.euler_number!=mesh.euler_number or
            result.body_count!=mesh.body_count):raise ValueError("Topology changed")
    return result,swaps


def turn_uv(faces,uv,weld,swaps):
    """Translate oriented replacements to the split UV indices of the actual GLB."""
    result=faces.copy()
    def key(face):return tuple(np.roll(face,-face.argmin()))
    mapping={key(face):i for i,face in enumerate(weld[faces])}
    if len(mapping)!=len(faces):raise ValueError("Repeated face")
    def signed(tri):
        a,b,c=uv[tri].astype(float).transpose(1,0,2)
        x,y=b-a,c-a
        return x[:,0]*y[:,1]-x[:,1]*y[:,0]
    for old,new in swaps:
        if not np.array_equal(alternate(old),new):raise ValueError("Unexpected replacement")
        ids=[mapping[key(face)] for face in np.asarray(old)]
        raw=result[ids]
        vertices=np.unique(raw)
        if len(vertices)!=4:raise ValueError("Cannot flip across an atlas seam")
        table=dict(zip(weld[vertices],vertices))
        updated=np.array([[table[v] for v in face] for face in new])
        areas=np.r_[signed(raw),signed(updated)]
        if not ((areas>0.).all() or (areas<0.).all()):raise ValueError("Folded UV chart")
        result[ids]=updated
    return result


def balance(k,mesh,rig,joint,old,new,tick):
    """Optimise four existing nonnegative weights per vertex against the original motion."""
    from refine_fold import metrics,replay
    moving=np.flatnonzero(((rig.ids==joint)&(rig.weights>0.)).any(1))
    if not 0<len(moving)<.075*len(mesh.vertices):raise ValueError("Not a local patch")
    faces=mesh.faces[np.isin(mesh.faces,moving).any(1)]
    edges=mesh.edges_unique[np.isin(mesh.edges_unique,moving).any(1)]
    ids=np.unique(faces)
    a,b=gpu(np.searchsorted(ids,edges),torch.long).T
    i,j,z=gpu(np.searchsorted(ids,faces),torch.long).T
    v=gpu(mesh.vertices)
    q=gpu(ids,torch.long)
    x,y=old[:,q],new[:,q]
    length=(v[q[a]]-v[q[b]]).norm(dim=1)
    def normal(t):return torch.linalg.cross(t[:,j]-t[:,i],t[:,z]-t[:,i])
    n=normal(x)
    reference=n/n.square().sum(-1,keepdim=True).clamp_min(.000001)
    r,p=subposes(rig,16)
    ji=rig.ids[ids]
    relative=v[q][:,None]-gpu(rig.joints[ji])
    impact=(gpu(r[:,ji])@relative[None,...,None])[...,0]+gpu(p[:,ji])-y[:,:,None]
    curr=gpu(rig.weights[ids])
    active=gpu(np.isin(ids,moving))[:,None]
    offset=torch.zeros_like(curr,requires_grad=True)
    opt=torch.optim.Adam([offset],lr=.002)
    tri=gpu(mesh.faces,torch.int32)
    baseline=metrics(mesh,old,new,gpu(moving,torch.long))["before"]
    for it in range(650):
        opt.zero_grad(set_to_none=True)
        weights=(curr+offset*active).clamp_min(.0003)
        shift=(weights/weights.sum(1,keepdim=True)-curr)*active
        trial=y+(impact*shift[None,...,None]).sum(2)
        area=(normal(trial)*reference).sum(-1)
        ratio=(trial[:,a]-trial[:,b]).norm(dim=2)/length
        penalty=.02*(shift.square().sum()+.04*(trial-y).square().sum()/len(y))
        compression=baseline["compression"]+.008
        stretch=baseline["stretch"]-.004
        energy=(.44-area).relu().square().sum()+penalty+3.2*(
            (compression-ratio).relu().square().sum()+(ratio-stretch).relu().square().sum())
        if it%25==0 or it==649:
            with torch.no_grad():
                if float(area.min())>=.43 and float(shift.abs().max())<=.16:
                    update=rig.weights.copy()
                    update[moving]=(curr+shift)[torch.where(active[:,0]>0)[0]].cpu().numpy()
                    candidate=replace(rig,weights=update)
                    actual=replay(v,candidate)
                    if not len(detect(k,torch.cat([actual,v[None]]),tri)):
                        check=metrics(mesh,old,actual,gpu(moving,torch.long))
                        after=check["after"]
                        if (not after["reversals"] and after["compression"]>=baseline["compression"] and
                                after["stretch"]<=baseline["stretch"] and after["strain"]<=baseline["strain"]
                                and check["area_min"]>=.43):
                            info=dict(iteration=it,vertices=len(moving),max_weight_change=float(shift.abs().max()))
                            tick(("skin balance",info))
                            return candidate,info
        energy.backward()
        opt.param_groups[0]["lr"]=.002*(1.-.94*it/650)
        opt.step()
    raise ValueError("Could not preserve the folding surface")