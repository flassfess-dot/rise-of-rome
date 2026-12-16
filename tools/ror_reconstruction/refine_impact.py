"""Check narrow contact intervals between ordinary animation samples."""
import numpy as np
import torch

from refine_subframe import subposes
from refine_correct import schedule,phase_schedule
from refine_contours import Kernels,gpu
from refine_contact import detect


def sample_field(skin,steps):
    r,p=subposes(skin,steps)
    shift=p-(r@skin.joints[None,:,:,None])[...,0]
    return np.concatenate([r,shift[...,None]],axis=-1)


def transforms(linear,ids,weights):
    field=linear[:,ids[:,0]]*weights[:,0,None,None]
    for i in range(1,ids.shape[1]):
        field.add_(linear[:,ids[:,i]]*weights[:,i,None,None])
    return field


@torch.no_grad()
def sweep(k,mesh,skin,shape,steps,linear=None,times=None,keywise=False):
    if times is not None:
        if linear is None:linear=at_times(skin,times,steps)
        frames=len(times)
    else:
        if linear is None:linear=sample_field(skin,steps)
        frames=len(skin.world)*steps
    if len(linear)!=frames:raise ValueError("Check sampling grid")
    poses=gpu(linear)
    f=gpu(mesh.faces,torch.int32)
    v=gpu(mesh.vertices)
    ids=gpu(skin.ids,torch.long)
    weights=gpu(skin.weights)
    if shape is not None:
        basis=phase_schedule if keywise else schedule
        weights_at_time=basis(len(skin.world),len(shape),steps)
        coeff=gpu(weights_at_time if times is None else weights_at_time[times])
        knots=gpu(shape).flatten(1)
    pairs=[]
    for start in range(0,frames,48):
        part=slice(start,start+48)
        field=transforms(poses[part],ids,weights)
        points=v if shape is None else v+(coeff[part]@knots).reshape(-1,len(v),3)
        xyz=(field[...,:3]@points[...,None])[...,0]+field[...,3]
        del field,points
        hits=detect(k,xyz.contiguous(),f)
        if len(hits):
            hits[:,0]+=start
            ids_host=hits.cpu().numpy()
            if times is not None:ids_host[:,0]=times[ids_host[:,0]]
            pairs.append(ids_host)
    return np.vstack(pairs) if pairs else np.empty((0,3),int)


def at_times(skin,times,steps):
    """The same shortest arcs as subposes, evaluated only in the contact windows."""
    from scipy.spatial.transform import Rotation
    r,p=skin.world,skin.pos
    count,bones=p.shape[:2]
    inv=r[:,skin.parents[1:]].transpose(0,1,3,2)
    a,b=r.copy(),p.copy()
    a[:,1:]=inv@r[:,1:]
    b[:,1:]=(inv@(p[:,1:]-p[:,skin.parents[1:]])[...,None])[...,0]
    change=a.transpose(0,1,3,2)@np.roll(a,-1,axis=0)
    axis=Rotation.from_matrix(change.reshape(-1,3,3)).as_rotvec().reshape(count,bones,3)
    t,u=np.divmod(times,steps)
    u=u[:,None,None]/steps
    pose=a[t]@Rotation.from_rotvec((axis[t]*u).reshape(-1,3)).as_matrix().reshape(-1,bones,3,3)
    pos=b[t]*(1.-u)+b[(t+1)%count]*u
    for j in range(1,bones):
        parent=skin.parents[j]
        pos[:,j]=pos[:,parent]+(pose[:,parent]@pos[:,j,:,None])[...,0]
        pose[:,j]=pose[:,parent]@pose[:,j]
    shift=pos-(pose@skin.joints[None,:,:,None])[...,0]
    return np.concatenate([pose,shift[...,None]],axis=-1)


def penetration(xyz,pairs,*,in_plane=False):
    """Signed separation of two triangles on all nondegenerate separating axes."""
    a,b=xyz[:,pairs[:,0]],xyz[:,pairs[:,1]]
    e=a-a.roll(-1,2)
    f=b-b.roll(-1,2)
    axes=torch.cat((torch.linalg.cross(e[:,:,0],e[:,:,1])[:,:,None],
                    torch.linalg.cross(f[:,:,0],f[:,:,1])[:,:,None],
                    torch.linalg.cross(e[:,:,:,None],f[:,:,None,:]).flatten(2,3)),dim=2)
    if in_plane:
        # Parallel coplanar faces share the same normal. Also test the six
        # edge normals in the face planes. A positive interval still proves
        # strict separation even if the normals are only nearly parallel.
        side_a=torch.linalg.cross(e,axes[:,:,:1])
        side_b=torch.linalg.cross(f,axes[:,:,1:2])
        axes=torch.cat((axes,side_a,side_b),dim=2)
    length=axes.norm(dim=-1,keepdim=True)
    normal=axes/length.clamp_min(1.e-10)
    p=a@normal.transpose(-1,-2)
    q=b@normal.transpose(-1,-2)
    return torch.maximum(p.amin(2)-q.amax(2),q.amin(2)-p.amax(2)).masked_fill(length[...,0]<1.e-7,-1.e6).amax(2)


def relief(m,sk,sh,hits,maximum=.67,steps=128,iterations=240,threshold=.023):
    pairs=np.unique(np.sort(hits[:,1:],axis=1),axis=0)
    ids=np.unique(m.faces[pairs])
    times=np.unique((hits[:,0,None]+np.arange(-6,7))%(steps*len(sk.world)))
    kernel=schedule(len(sk.world),len(sh),steps)
    field=at_times(sk,times,steps)
    linear=(field[:,sk.ids[ids]]*sk.weights[ids][None,:,:,None,None]).sum(2)
    F=torch.as_tensor(linear)
    V=torch.as_tensor(m.vertices[ids])
    B=(F[...,:3]@V[...,None])[...,0]+F[...,3]
    W=torch.as_tensor(kernel[times])
    P=torch.as_tensor(np.searchsorted(ids,m.faces[pairs]))
    initial=torch.as_tensor(sh[:,ids]).double()
    Z=initial.detach().clone().requires_grad_()
    opt=torch.optim.Adam([Z],lr=.006)
    keep=None
    for i in range(iterations+1):
        opt.param_groups[0]["lr"]=.008*(.02+.98*(1-i/iterations)**1.5)
        opt.zero_grad(set_to_none=True)
        D=(W@Z.flatten(1)).reshape(-1,len(ids),3)
        x=B+(F[...,:3]@D[...,None])[...,0]
        gap=penetration(x,P)
        a,b,c=P.view(-1,3).T
        def normal(y):return torch.linalg.cross(y[:,b]-y[:,a],y[:,c]-y[:,a])
        u=normal(B)
        r=(normal(x)*u).sum(2)/u.square().sum(2).clamp_min(1.e-10)
        off=Z-initial
        loss=(threshold-gap).relu().square().sum()+.0005*off.square().sum()+.01*(.49-r).relu().square().sum()
        if keep is None or float(loss.detach())<keep[0]:keep=(float(loss.detach()),Z.detach().clone())
        if i==iterations:break
        loss.backward()
        opt.step()
        with torch.no_grad():Z.mul_((maximum/Z.norm(dim=2,keepdim=True).clamp_min(.001)).clamp_max(1.))
    out=sh.copy()
    out[:,ids]=keep[1].numpy()
    return out


def windows(hits,period,radius=108):
    return np.unique((hits[:,0,None]*8+np.arange(-radius,radius+1))%(period*1024))


def write_turns(src,dest,scale,mesh,swaps):
    """Replace only the diagonals inside valid UV charts, then rebuild the normals."""
    from scipy.spatial import cKDTree
    from rig_gltf import TO_GLTF,accessor,read_glb,save_glb
    from refine_relax import turn_uv
    tree,raw=read_glb(src)
    binary=bytearray(raw)
    item,=tree["meshes"]
    part,=item["primitives"]
    if "targets" in part:raise ValueError("Expected uncorrected surface")
    def attr(name):return accessor(tree,binary,part["attributes"][name])
    dist,ids=cKDTree(mesh.vertices).query(attr("POSITION")@TO_GLTF/scale)
    if dist.max()>.0004 or len(np.unique(ids))!=len(mesh.vertices):raise ValueError("Vertex mismatch")
    f=accessor(tree,binary,part["indices"]).reshape(-1,3)
    f[:]=turn_uv(f,attr("TEXCOORD_0"),ids,swaps)
    attr("NORMAL")[:]=mesh.vertex_normals[ids]@TO_GLTF.T
    save_glb(tree,binary,dest)


def redundant_shell(seq,mesh,skin,shape,seed,k):
    """Only a tiny separate shell with no silhouette contribution in any key can be dropped."""
    from refine_islands import groups,subset
    from refine_resurface import shell_support
    candidates=[]
    for ids in groups(mesh,skin):
        membership=np.isin(mesh.faces[seed[:,1:],0],ids)
        if ((membership.sum(1)==1).all() and np.linalg.norm(np.ptp(mesh.vertices[ids],axis=0))<=2.):
            candidates.append(ids)
    if len(candidates)!=1:raise ValueError("No unique small component causing all contacts")
    ids=candidates[0]
    coeff=schedule(seq.period,len(shape))
    pose=sample_field(skin,1)
    field=transforms(gpu(pose),gpu(skin.ids,torch.long),gpu(skin.weights))
    v=gpu(mesh.vertices)+(gpu(coeff)@gpu(shape).flatten(1)).reshape(seq.period,-1,3)
    xyz=(field[...,:3]@v[...,None])[...,0]+field[...,3]
    info=shell_support(k,seq,30,mesh,xyz.contiguous(),ids)
    if info["pins"] or info["background"] or len(info["visible"])>12:
        raise ValueError("Small component contributes visible detail")
    reduced,rig=subset(mesh,skin,candidates)
    keep=np.setdiff1d(np.arange(len(mesh.vertices)),ids)
    shell=dict(vertices=ids.tolist(),diameter_px=float(np.linalg.norm(np.ptp(mesh.vertices[ids],axis=0))),
               visible=len(info["visible"]),supported=0,background=0)
    return reduced,rig,shape[:,keep],shell


def masks(seq,prior,dest):
    """Check all rasterized silhouettes again after exporting the reduced mesh."""
    from night_hull import native
    from night_review import playback,pairs
    from refine_source import ROOT
    lib=native(ROOT)
    data=[playback(k/"walk.glb") for k in (prior,dest)]
    count=0
    for d in range(32):
        frames=[pairs(lib,seq,model,30,d) for model in data]
        for (_,a),(_,b) in zip(*frames,strict=True):
            if not np.array_equal(np.asarray(a.getchannel("A"))>127,np.asarray(b.getchannel("A"))>127):
                raise ValueError("Removing a small component changed a silhouette")
            count+=1
    if count!=seq.period*32:raise ValueError("Missing frames")
    return count


def split_rigid(mesh,skin,shape,hits,rigid):
    """Classify only internal pairs of an exact rigid body. Keep every time for replay."""
    if rigid is None or not len(hits):return hits,[]
    if (len(rigid)<4 or len(np.unique(skin.ids[rigid,0]))!=1 or
            not np.all(skin.weights[rigid,0]==1.) or np.any(skin.weights[rigid,1:]!=0.) or
            np.any(shape[:,rigid]!=0.)):
        raise ValueError("Expected rigid basket weights and zero corrections")
    pair=mesh.faces[hits[:,1:]]
    internal=np.isin(pair,rigid).all((1,2))
    if not internal.any():return hits,[]
    v=torch.as_tensor(np.asarray(mesh.vertices),dtype=torch.float64)
    g=penetration(v[None],torch.as_tensor(pair[internal],dtype=torch.long),in_plane=True)[0]
    if not torch.all(torch.isfinite(g)&(g>1.e-8)):
        raise ValueError("No separation within rigid component")
    return hits[~internal],np.unique(hits[internal,0]).tolist()


def refit(mesh,skin,shape,maximum,edges,tick,prune=None,gap=None,radius=16,rigid=None,collapse=None):
    from refine_relax import retriangulate
    k=Kernels()
    linear=sample_field(skin,128)
    seed=sweep(k,mesh,skin,shape,128,linear)
    if not len(seed) or len(seed)>512:raise ValueError("Expected short contact intervals")
    times=windows(seed,len(skin.world))
    initial=seed
    if rigid is not None:
        if not edges or gap or prune:raise ValueError("Only edge swaps outside the basket")
        if np.any(np.isin(mesh.faces[np.asarray(edges)],rigid)):raise ValueError("Modified basket connectivity")
        seed,_=split_rigid(mesh,skin,shape,seed,rigid)
        if not len(seed):raise ValueError("No body contact")
    if len(times)>3500:raise ValueError("Too many contact intervals")
    swaps=[]
    if collapse and (prune is not None or rigid is not None or gap):
        raise ValueError("Only plain local replacements")
    source=mesh
    shell=None
    remaining=seed
    if prune is not None:
        if edges:raise ValueError("Choose only one topology change")
        mesh,skin,shape,shell=redundant_shell(prune,mesh,skin,shape,seed,k)
        remaining=sweep(k,mesh,skin,shape,128,linear)
        tick(("shell",shell,len(remaining)))
        if len(remaining):raise ValueError("Contact persists outside the removed component")
    if edges:mesh,swaps=retriangulate(mesh,edges)
    if collapse:
        from refine_contract import contract
        contact_ids=np.unique(source.faces[seed[:,1:]])
        if any(a not in contact_ids for a,b in collapse):raise ValueError("Collapse outside contact")
        mesh,skin,shape,reduction,mapping=contract(mesh,skin,shape,collapse)
        tick(("collapsed",reduction))
    if edges or collapse:
        remaining=sweep(k,mesh,skin,shape,128,linear)
        if rigid is not None:
            remaining,_=split_rigid(mesh,skin,shape,remaining,rigid)
            if len(remaining):raise ValueError("Additional body contact after swaps")
        if len(remaining)>=len(seed):raise ValueError("No improvement after turning edges")
        times=np.union1d(times,windows(remaining,len(skin.world)))
    tick(("contact windows",len(seed),len(remaining),len(times)))
    out=shape
    if len(remaining) and gap is not None:
        from refine_separate import constrained
        dense=sweep(k,mesh,skin,shape,1024,times=times)
        for group in np.split(dense,np.where(np.diff(dense[:,0])>=48)[0]+1):
            if len(group):
                out=constrained(mesh,skin,out,group,maximum,eps=gap,radius=radius,iterations=26 if radius>16 else 14)
                tick(("local separation",int(group[0,0]),len(group),float(np.linalg.norm(out-shape,axis=2).max())))
    elif len(remaining):
        out=relief(mesh,skin,shape,remaining,maximum)
    info=dict(samples=128*len(skin.world),before=len(seed),post_turn=len(remaining),
              steps=128,local_steps=1024,local_samples=len(times),turns=swaps,
              times=np.unique(seed[:,0]).tolist())
    if collapse:
        info["contraction"]=reduction
        info["_mapping"]=mapping
    if gap is not None:info.update(gap=gap,radius=radius)
    if shell:info["shell"]=shell
    if rigid is not None:info["rigid_check"]=dict(source=np.unique(initial[:,0]).tolist(),check=[])
    return mesh,skin,shape,out,info,times


def check(mesh,skin,shape,original,info,times,tick,rigid=None):
    k=Kernels()
    for steps,portion in [(128,None),(1024,times)]:
        row=sweep(k,mesh,skin,shape,steps,times=portion)
        if rigid is not None:
            row,fixed=split_rigid(mesh,skin,shape,row,rigid)
            info["rigid_check"]["check"].extend([int(t)*int(1024//steps) for t in fixed])
        tick(("post-guard scan",steps,len(row),row[:6].tolist()))
        if len(row):raise ValueError("Contact between regular samples")
    delta=np.linalg.norm(shape-original,axis=2)
    info.update(after=0,local_after=0,maximum_px=float(delta.max()),
                vertices=int(np.count_nonzero(delta.max(0))))
    if info["maximum_px"]>.5:raise ValueError("Large change in corrective controls")



def confirm_rigid(dest,ms,interval):
    from refine_motion import inspect
    data=interval["rigid_check"]
    times=sorted(set(data["check"])|{int(t)*8 for t in data["source"]})
    data["check"]=times
    # inspect() advances in units of ms/128. Here the finer grid uses 1024 ticks per phase.
    replay=inspect(dest,ms/8.,times)
    if [t for t,n in replay]!=times or any(n for t,n in replay):
        raise ValueError("Contact confirmed on the exported rig")
    data["blender"]=replay