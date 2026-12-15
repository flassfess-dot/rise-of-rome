"""Resolve residual isolated intersections in a single rest mesh, with the animation fixed."""
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from refine_contours import Kernels, gpu, edge_faces
from refine_contact import Contact


def subposes(skin,substeps=4):
    """Match GLB LINEAR translations and the shortest rotation arc in parent space."""
    r,p=skin.world,skin.pos
    count,bones=p.shape[:2]
    inv=r[:,skin.parents[1:]].transpose(0,1,3,2)
    local_r,local_p=r.copy(),p.copy()
    local_r[:,1:]=inv@r[:,1:]
    local_p[:,1:]=(inv@(p[:,1:]-p[:,skin.parents[1:]])[...,None])[...,0]
    change=local_r.transpose(0,1,3,2)@np.roll(local_r,-1,axis=0)
    axis=Rotation.from_matrix(change.reshape(-1,3,3)).as_rotvec()
    rs,ps=[],[]
    for k in range(substeps):
        u=k/substeps
        pose=local_r@Rotation.from_rotvec(axis*u).as_matrix().reshape(count,bones,3,3)
        pos=local_p*(1-u)+np.roll(local_p,-1,axis=0)*u
        for b in range(1,bones):
            parent=skin.parents[b]
            pos[:,b]=pos[:,parent]+(pose[:,parent]@pos[:,b,:,None])[...,0]
            pose[:,b]=pose[:,parent]@pose[:,b]
        rs.append(pose)
        ps.append(pos)
    return (np.stack(rs,1).reshape(-1,bones,3,3),
            np.stack(ps,1).reshape(-1,bones,3))


def affine(skin,substeps=4):
    # The linear part for each vertex can be cached because the solver
    # changes the rest positions only, leaving all joint motion unchanged.
    r,p=subposes(skin,substeps)
    shift=p-(r@skin.joints[None,:,:,None])[...,0]
    M=gpu(np.concatenate([r,shift[...,None]],axis=-1))
    w=gpu(skin.weights)
    ids=gpu(skin.ids,torch.long)
    result=torch.zeros((len(M),len(ids),3,4),device="cuda")
    for k in range(4):
        for i in range(0,len(M),96):
            result[i:i+96].add_(M[i:i+96,ids[:,k]]*w[None,:,k,None,None])
    return result


def repair(mesh,skin,tick,iterations=65,include_rest=False,substeps=4):
    if substeps not in (4,8,16):raise ValueError('Expected 4, 8 or 16 samples per interval')
    field=affine(skin,substeps)
    if include_rest:
        identity=torch.eye(3,4,device=field.device).expand(1,field.shape[1],3,4)
        field=torch.cat((field,identity))
    base=gpu(mesh.vertices)
    model=SimpleNamespace(k=Kernels(),faces=gpu(mesh.faces,torch.int32))
    contacts=Contact(model)
    a,b=gpu(edge_faces(mesh.faces)[:,:2],torch.long).T
    i,j,k=model.faces.T
    normal=torch.linalg.cross(base[j]-base[i],base[k]-base[i])
    area=normal.norm(dim=-1).clamp_min(.001)
    normal=normal/area[:,None]
    locked=np.array([name.startswith(("Wheel.","Detail.","Basket")) and name!="Detail.Support" for name in skin.names])
    fixed=locked[skin.ids[:,0]]
    if "Basket" in skin.names:
        # Keep the rigid load and its grasp rigid. The outer wrist blends into
        # the forearm and can still need small rest corrections at a crease.
        hand=skin.ids[:,0]==skin.names.index("Basket")
        fixed[hand]=skin.weights[hand,0]>.975
    fixed=gpu(fixed,torch.bool)
    delta=torch.zeros_like(base,requires_grad=True)
    optimizer=torch.optim.Adam([delta],lr=.017)
    history=[]
    best=None
    with torch.no_grad():
        L=field[:,:,:,:3].contiguous()
        original=(L@base[None,:,:,None])[...,0]+field[:,:,:,3]
        del field
    for it in range(iterations+1):
        moved=original+(L@delta[None,:,:,None])[...,0]
        if it%4==0 or it==iterations:
            pairs=contacts.refresh(moved.detach().contiguous())
            peak,total=contacts.peak,contacts.total
            if it==0 or it%12==0 or it==iterations or not total:
                tick(("contact",it,peak,total))
            rest_pairs=int((pairs[:,0]==len(moved)-1).sum()) if include_rest else 0
            history.append([it,peak,total]+([rest_pairs] if include_rest else []))
            # Avoid moving the entire surface to resolve deep topology defects.
            if total>18000:break
            key=(total,peak)
            if (best is None or key<best[0]) and (not include_rest or rest_pairs<=history[0][3]):
                best=(key,delta.detach().clone())
            if not total:break
        if it==iterations:break
        # A local Laplacian spreads small adjustments, protecting skin around
        # the contact. Reject solutions that turn over a triangle.
        d=delta[b]-delta[a]
        rest=base+delta
        signed=(torch.linalg.cross(rest[j]-rest[i],rest[k]-rest[i])*normal).sum(-1)
        barrier=((area*.74-signed).relu().square()/area.clamp_min(.05)).sum()
        penalty=.012*delta.square().sum()+.004*d.square().sum()+barrier*6
        loss=contacts.loss(moved)+penalty
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.param_groups[0]["lr"]=.017*(1.-.86*it/iterations)
        optimizer.step()
        with torch.no_grad():
            delta[fixed]=0
            delta.mul_((.36/delta.norm(dim=1,keepdim=True).clamp_min(.001)).clamp_max(1.))
    if best is None or best[0][0]>=history[0][2]:return mesh,history
    diff=best[1].cpu().numpy()
    updated=mesh.copy()
    updated.vertices=np.asarray(mesh.vertices)+diff
    if not updated.is_volume or (updated.face_normals*mesh.face_normals).sum(1).min()<.15:
        tick("Unsafe rest distortion. Keeping the input mesh.")
        return mesh,history
    tick(("correction_px",float(np.linalg.norm(diff,axis=1).max())))
    return updated,history