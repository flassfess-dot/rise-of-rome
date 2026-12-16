"""Bound changes to the oriented area and metric of a clean parent surface."""
import numpy as np
import torch

from refine_contours import Kernels,edge_faces,gpu
from refine_contact import detect
from refine_correct import schedule,poses,phase_schedule
from refine_subframe import affine


def triangle_ratios(old,new,faces,edges):
    i,j,k=faces.T
    a,b=edges.T
    def normal(x):
        return torch.linalg.cross(x[:,j]-x[:,i],x[:,k]-x[:,i])
    n=normal(old)
    ratio=(normal(new)*n).sum(2)/n.square().sum(2).clamp_min(1.e-20)
    length=(new[:,a]-new[:,b]).norm(dim=2)/(old[:,a]-old[:,b]).norm(dim=2).clamp_min(1.e-10)
    return ratio,length


def soften(faces,mask,steps):
    """Fall back locally, feathering the edge of the restored region."""
    weights=torch.ones(len(mask),device=mask.device)
    weights[mask]=0.
    reach=mask.clone()
    for i in range(1,steps):
        new=faces[reach[faces].any(1)].flatten().unique()
        new=new[~reach[new]]
        weights[new]=i/steps
        reach[new]=True
    return weights


def project_shape(shapes,field,base,weights,mesh_v,new,bad_faces,bad_edges):
    """Project local signed-area and edge violations onto the active controls."""
    num,n=shapes.shape[:2]
    inv=torch.eye(num,device=shapes.device)
    timeline=torch.cat([weights,inv],0)
    accum=torch.zeros_like(shapes).reshape(-1,3)
    counts=torch.zeros_like(accum[:,:1])

    def correct(table,is_face):
        if not table:return
        records=torch.cat(table)
        times=records[:,0]
        ids=records[:,1:]
        t=times.clamp_max(len(base)-1)
        old=base[t[:,None],ids]
        xyz=new[t[:,None],ids]
        linear=field[t[:,None],ids,:,:3]
        rest=times>=len(base)
        old[rest]=mesh_v[ids[rest]]
        xyz[rest]=old[rest]+shapes[(times[rest]-len(base))[:,None],ids[rest]]
        linear[rest]=torch.eye(3,device=shapes.device)
        if is_face:
            first,second,third=old.unbind(1)
            normal=torch.linalg.cross(second-first,third-first)
            area=normal.norm(dim=1).clamp_min(1.e-10)
            unit=normal/area[:,None]
            a,b,c=xyz.unbind(1)
            signed=(torch.linalg.cross(b-a,c-a)*unit).sum(1)
            grad_b=torch.linalg.cross(c-a,unit)
            grad_c=torch.linalg.cross(unit,b-a)
            grad=torch.stack([-grad_b-grad_c,grad_b,grad_c],1)
            change=.51*area-signed
        else:
            edge=xyz[:,1]-xyz[:,0]
            current=edge.norm(dim=1).clamp_min(1.e-8)
            length=(old[:,1]-old[:,0]).norm(dim=1)
            direction=edge/current[:,None]
            grad=torch.stack([-direction,direction],1)
            change=(length*torch.where(current>length,1.255,.745))-current
        gradient=(linear.transpose(-1,-2)@grad[...,None])[...,0]
        w=timeline[times]
        norm=(gradient.square().sum((1,2))*w.square().sum(1)).clamp_min(1.e-12)
        scale=change/norm
        rows,slot=torch.where(w>.00001)
        values=(w[rows,slot]*scale[rows])[:,None,None]*gradient[rows]
        target=(slot[:,None]*n+ids[rows]).flatten()
        accum.index_add_(0,target,values.reshape(-1,3))
        counts.index_add_(0,target,torch.ones_like(target,dtype=shapes.dtype)[:,None])
    correct(bad_faces,True)
    correct(bad_edges,False)
    shift=(accum/counts.clamp_min(1.)).view_as(shapes)
    shapes+=shift*(.08/shift.norm(dim=2,keepdim=True).clamp_min(.005)).clamp_max(1.)


@torch.no_grad()
def guard(mesh,skin,delta,tick,samples=16,gradual=False,locked=None,reference=None,pinned=None,constant=False,detector=detect,keywise=False):
    if samples!=16 or (not keywise and len(delta)>24) or (keywise and constant):raise ValueError("Invalid corrective precision")
    k=Kernels()
    field=affine(skin,samples)
    basis=phase_schedule if keywise else schedule
    weights=gpu(basis(len(skin.world),len(delta),samples))
    v=gpu(mesh.vertices)
    base=(field[...,:3]@v[None,:,:,None])[...,0]+field[...,3]
    f=gpu(mesh.faces,torch.int32)
    faces=f.long()
    edges=gpu(edge_faces(mesh.faces)[:,:2],torch.long)
    if len(detector(k,base.contiguous(),f)):raise ValueError("Requires a clean clip at all samples")
    shapes=gpu(delta).clone()
    # Do not let a local displacement move the planted foot appreciably.
    contact=(base[:,:,2]-base[:,:,2].amin(1,keepdim=True)).amin(0)
    cap=.28+.72*(contact/4.).clamp(0,1)
    if locked is not None:cap[locked]=0.
    if gradual:cap=torch.minimum(cap,shapes.norm(dim=2).max())
    shapes*=torch.clamp(cap[None,:,None]/shapes.norm(dim=2,keepdim=True).clamp_min(.001),max=1.)
    anchor=None if reference is None else gpu(reference)
    if anchor is not None and (not gradual or anchor.shape!=shapes.shape):raise ValueError("Check reference controls")
    if pinned is not None:
        valid=np.shape(pinned)==(len(v),) or (keywise and np.shape(pinned)==tuple(shapes.shape[:2]))
        if anchor is None or locked is not None or not valid:
            raise ValueError("Pinned controls require an aligned reference")
        pinned=gpu(pinned,torch.bool)
    faded=torch.zeros(len(v),device=v.device)
    history=[]
    # The spline applied at a key can have shorter edges than any of its
    # individual control shapes. Project instead of repeatedly restoring that
    # invalid pre-skin shape when switching to one offset per phase.
    project_until=42 if keywise else 11
    for it in range((56 if keywise else 36) if gradual else 10):
        if constant:
            shapes.copy_(shapes.mean(0,keepdim=True).expand_as(shapes))
        if pinned is not None:
            if pinned.ndim==2:shapes[pinned]=anchor[pinned]
            else:shapes[:,pinned]=anchor[:,pinned]
        xyz=poses(field,base,weights,shapes)
        pairs=detector(k,xyz.contiguous(),f)
        bad=torch.zeros(len(v),device=v.device,dtype=torch.bool)
        if len(pairs):bad[faces[pairs[:,1:]].flatten()]=True
        offset=xyz[::samples]-base[::samples]
        second=(offset.roll(-1,0)+offset.roll(1,0)-2*offset).norm(dim=2).amax(0)
        bad|=second>.65
        worst=torch.zeros((3,),device=v.device)
        worst[:2]=1.
        bad_faces,bad_edges=[],[]
        for start in [-1,*range(0,len(base),32)]:
            if start<0:
                x=v.expand(len(shapes),-1,-1)
                y=x+shapes
            else:
                x,y=base[start:start+32],xyz[start:start+32]
            ratio,length=triangle_ratios(x,y,faces,edges)
            if gradual and it<project_until:
                for mask,index,group in ((ratio<.43,faces,bad_faces),((length<.70)|(length>1.30),edges,bad_edges)):
                    t,slot=torch.where(mask)
                    if len(slot):
                        group.append(torch.cat([(t+(len(base) if start<0 else start))[:,None],index[slot]],1))
            invalid=(ratio<.43).any(0)
            strain=((length<.70)|(length>1.30)).any(0)
            bad[faces[invalid].flatten()]=True
            bad[edges[strain].flatten()]=True
            worst[0]=torch.minimum(worst[0],ratio.min())
            worst[1]=torch.minimum(worst[1],length.min())
            worst[2]=torch.maximum(worst[2],length.max())
        row=dict(iteration=it,contacts=len(pairs),unsafe=int(bad.sum()),limited=int(faded.count_nonzero()),
                 area_min=float(worst[0]),edge_min=float(worst[1]),edge_max=float(worst[2]),
                 acceleration_px=float(second.max()),maximum_px=float((xyz-base).norm(dim=2).max()),
                 support_px=float((xyz[:,:,2].amin(1)-base[:,:,2].amin(1)).abs().max()))
        history.append(row)
        if it%6==0 and row["unsafe"]:tick(("guard",row))
        if not int(bad.sum()):
            if (not all(np.isfinite(list(row.values()))) or row["support_px"]>.30 or row["maximum_px"]>1.0001):
                raise ValueError(f"Unbounded correction {row}")
            tick(("bounded",row))
            return shapes.cpu().numpy(),xyz[::samples].cpu().numpy(),history
        faded[bad]+=1
        if gradual and it<project_until:
            project_shape(shapes,field,base,weights,v,xyz,bad_faces,bad_edges)
            shapes[:,second>.65]*=.92
            if len(pairs):
                impacted=faces[pairs[:,1:]].flatten().unique()
                if anchor is not None:shapes[:,impacted]=anchor[:,impacted]
                else:shapes[:,impacted]*=.83
            shapes*=torch.clamp(cap[None,:,None]/shapes.norm(dim=2,keepdim=True).clamp_min(.001),max=1.)
            continue
        if anchor is not None:
            if pinned is not None:
                factor=soften(faces,bad,4 if it<21 else 8)
                delta=shapes-anchor
                shapes.copy_(anchor+delta*factor[None,:,None])
                continue
            shapes[:,bad]=anchor[:,bad]
            continue
        radius=bad.clone()
        factor=torch.ones_like(faded)
        for gain in ((.79,.9) if gradual else (.68,.85)):
            radius[faces[radius[faces].any(1)].flatten()]=True
            factor[radius]=torch.minimum(factor[radius],torch.full_like(factor[radius],gain))
        factor[bad]=(.64 if it<16 else .32 if it<20 else 0.) if gradual else (.40 if it<3 else 0.)
        shapes*=factor[None,:,None]
    raise ValueError("Cannot preserve the reference shape at intermediate poses")
