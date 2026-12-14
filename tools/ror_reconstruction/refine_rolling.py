"""Fit one pair of rigid wheels to all directions, with the original spoke count and phase clock."""
from dataclasses import replace
import numpy as np
import torch
import trimesh

from refine_contours import Silhouettes, gpu
from refine_wheels import AXLES


def pieces(mesh):
    return sorted(trimesh.graph.connected_components(mesh.edges_unique,nodes=np.arange(len(mesh.vertices)),
                  engine="scipy"),key=len,reverse=True)


def controls(skin):
    return np.array([skin.names.index("Wheel.R"),skin.names.index("Wheel.L")])


def rims(mesh,skin):
    result=[]
    components=pieces(mesh)
    for joint in controls(skin):
        found=[c for c in components if len(c)>500 and np.all(skin.ids[c,0]==joint)]
        if len(found)!=1 or not (skin.weights[found[0],0]>.99999).all():
            raise ValueError("Missing or deformable wheel")
        result.append(found[0])
    return result


def redundant_shell(record):
    a,b=record["supported"],record["background"]
    if not record["crossings"]:
        return b>0 and b>=50*a and record["vertices"]<=4
    return (a<10 or a<2*b) and record["crossings"]>=10


def remove_fragments(mesh,skin,name,seq,angle):
    """Check support against the entire sheet before pruning single-horse hull fragments."""
    from refine_islands import subset,evidence
    from refine_fair import Replay
    if name not in ("chariot","chariot_archer"):return mesh,skin,[]
    groups=pieces(mesh)
    main,other=groups[0],groups[1:]
    if len(main)<12000 or len(main)>13000:raise ValueError("Expected the single horse template")
    # Keep both outer caps, crest, high paired fittings and all rigid details.
    rigid=np.array([joint.startswith(("Wheel.","Detail.")) for joint in skin.names])
    candidates=[]
    for group in other:
        center=mesh.vertices[group].mean(0)
        if len(group)>22 or center[1]<-180 or (rigid[skin.ids[group]]&(skin.weights[group]>0)).any():continue
        if name=="chariot_archer" and center[2]>143 and center[1]>88:continue
        candidates.append(group)
    if not candidates:return mesh,skin,[]
    report=evidence(seq,angle,mesh,skin,candidates)
    pairs=Replay(mesh,skin).collisions()
    tri=mesh.faces[pairs[:,1:],0]
    remove=[]
    for group,record in zip(candidates,report):
        record["crossings"]=int(np.isin(tri,group).any(1).sum())
        record["removed"]=redundant_shell(record)
        if record["removed"]:remove.append(group)
    return *subset(mesh,skin,remove),report


def basis(points,metrics,bind,radius,width):
    """Shared radial, tangential and thickness corrections in axle coordinates.

    All spoke sectors receive the same edit before rigging. There are no
    per-frame parameters. Local changes taper off near the hub and the rim.
    """
    x,y,z=points.T
    r=np.hypot(y,z).clip(.01)
    radial=np.column_stack([np.zeros_like(r),y/r,z/r])
    tangent=np.column_stack([np.zeros_like(r),-z/r,y/r])
    axial=np.column_stack([np.tanh(x/1.35),np.zeros_like(r),np.zeros_like(r)])
    period=2*np.pi/metrics["spokes"]
    phase=np.radians(metrics["phase"]+bind*metrics["step"])
    a=(np.arctan2(z,y)-phase+period/2)%period-period/2
    middle=radius-width*.5
    rim=np.clip((r-(radius-width-1))/2,0.,1.)
    hub=np.clip((10-r)/4,0.,1.)
    spoke=(1-hub)*(1-rim)
    transverse=tangent*np.tanh(r*np.sin(a*metrics['spokes'])/(1.4*metrics['spokes']))[:,None]
    radial_spread=np.tanh((r-middle)/max(.6,width*.3))
    def scale(u,f):return u*f[:,None]
    fields=[scale(radial,rim),scale(radial,rim*radial_spread),scale(axial,rim),
            scale(radial,hub*np.clip(r/5,0,1.)),scale(axial,hub),scale(axial,spoke),scale(tangent,r/45.)]
    for center in np.linspace(8,radius-width,5):
        h=np.exp(-.5*((r-center)/6)**2)
        fields.append(scale(transverse,spoke*h))
    # Blend each displacement over a local neighborhood. This protects
    # sliver triangles at the transition between spoke and rim.
    from scipy.spatial import cKDTree
    points=np.asarray(points)
    stack=np.stack(fields,-1)
    tree=cKDTree(points)
    distance,indices=tree.query(points,k=min(20,len(points)))
    w=np.exp(-.5*(distance/1.26)**2)
    w/=w.sum(axis=1,keepdims=True)
    return (stack[indices]*w[:,:,None,None]).sum(1)


def calibrate(seq,angle,mesh,skin,metrics,bind,tick,steps=115):
    joints=controls(skin)
    wheel=rims(mesh,skin)
    _,_,_,radius,width,_=AXLES[seq.unit.name]
    side=np.concatenate([np.full(len(c),i,int) for i,c in enumerate(wheel)])
    ids=np.concatenate(wheel)
    local=mesh.vertices[ids]-skin.joints[joints[side]]
    base=gpu(local)
    field=gpu(basis(local,metrics,bind,radius,width))
    model=Silhouettes(seq,angle,mesh)
    before=gpu(skin.points(mesh.vertices))
    rot=gpu(skin.world[:,joints[side]])
    center=gpu(skin.pos[:,joints[side]])
    variables=torch.zeros(3+field.shape[2],device="cuda",requires_grad=True)
    opt=torch.optim.Adam([variables],lr=.046)
    directions=gpu(np.array([[-1.,1.,1.],[1.,1.,1.]]))
    axes=gpu(side,torch.long)
    index=gpu(ids,torch.long)
    mapping=np.full(len(mesh.vertices),-1)
    mapping[ids]=np.arange(len(ids))
    f=mapping[mesh.faces]
    i,j,k=gpu(f[(f>=0).all(1)],torch.long).T
    def normal(v):
        return torch.linalg.cross(v[j]-v[i],v[k]-v[i])
    initial=normal(base)
    area=initial.norm(dim=1).clamp_min(.0001)
    unit=initial/area[:,None]
    history=[]
    best=None
    for it in range(steps+1):
        frac=it/max(steps,1)
        shape=base+field@variables[3:]
        shifts=directions*variables[:3]
        pose=(rot@shape[None,:,:,None])[...,0]+center+shifts[axes]
        xyz=before.clone()
        xyz[:,index]=pose.detach()
        grad,score=model.forces(xyz,limit=1.6,fine=1.6+frac*1.35)
        signed=(normal(shape)*unit).sum(1)
        if it%5==0 or it==steps:
            ratio=(signed/area).min().item()
            value=float(score)
            if it%40==0 or it==steps:tick(("rims",it,round(value,6),round(ratio,3)))
            history.append([it,value,ratio])
            if ratio>.23 and (best is None or value>best[0]):
                best=(value,variables.detach().clone())
        if it==steps:break
        penalty=(.003*variables.square().sum()+1500.*((.58-signed/area).relu().square()).sum()+
                 20.*(variables.abs()-1.45).relu().square().sum()+
                 100.*(-variables[0]).relu().square())
        opt.zero_grad(set_to_none=True)
        torch.autograd.backward((pose,penalty),(grad[:,index],torch.ones_like(penalty)))
        opt.param_groups[0]["lr"]=.046*(1-.96*frac)
        opt.step()
    if best is None:raise ValueError("Invalid wheel shape")
    score,param=best
    offsets=(directions*param[:3]).cpu().numpy()
    updated=replace(skin,pos=skin.pos.copy(),joints=skin.joints.copy(),tips=skin.tips.copy())
    result=mesh.copy()
    result.vertices[ids]+= (field@param[3:]).cpu().numpy()
    for joint,delta in zip(joints,offsets):
        moving=(skin.ids[:,0]==joint)
        if not (skin.weights[moving,0]>.99999).all():raise ValueError("Mixed weights on rigid joint")
        result.vertices[moving]+=delta
        updated.pos[:,joint]+=delta
        updated.joints[joint]+=delta
        updated.tips[joint]+=delta
    if not result.is_volume:raise ValueError("Wheel fit opened a surface")
    return result,updated,dict(history=history,params=param.cpu().tolist(),mean=score)