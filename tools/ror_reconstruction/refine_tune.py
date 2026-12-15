"""Direct inverse rendering over rest shape, weights and rigid joint transforms."""
import argparse
import time
import numpy as np
import torch
from refine_contact import Contact
from refine_source import output_folder

from refine_contours import Silhouettes, edge_faces, gpu
from refine_fit import Skin, fit
from refine_shape import prepare,cached_surface,ROOT
from night_worker import save


def quaternion_step(v):
    # Unit quaternion with positive scalar, relative to the measured orientation.
    x,y,z=v.unbind(-1)
    f=2/(1.+x*x+y*y+z*z)
    return torch.stack((1-f*(y*y+z*z), f*(x*y-z), f*(x*z+y),
                        f*(x*y+z), 1-f*(x*x+z*z), f*(y*z-x),
                        f*(x*z-y), f*(y*z+x), 1-f*(x*x+y*y)),dim=-1).reshape(*x.shape,3,3)


def focus_gain(matches,view,strength):
    """Raise pressure on frames lagging the simultaneous opposite views."""
    lag=matches.median(dim=1).values-matches[:,view]
    gap=(lag-.025).clamp(min=0.,max=.18)
    gain=(gap+.25*gap.roll(1)+.25*gap.roll(-1))/1.5
    return (gain*strength)[:,None,None]


def optimize(seq,mesh,skin,angle,tick,iterations=160,learn_rest=True,clearance=None,polish=False,precise=False,subdivided=False,shape_filter=None,settle=False,balance=0.):
    if iterations<1:raise ValueError("Positive iteration count required")
    if balance<0 or (balance and not precise):raise ValueError("Balancing requires a precision pass")
    model=Silhouettes(seq,angle,mesh)
    view=None
    contacts=Contact(model)
    v=gpu(mesh.vertices)
    p0=gpu(skin.pos)
    r0=gpu(skin.world)
    ids=gpu(skin.ids,torch.long)
    w0=gpu(skin.weights)
    pivot=gpu(skin.joints)
    logw=torch.log(w0.clamp_min(.00001))
    edge=gpu(edge_faces(mesh.faces)[:,:2],torch.long)
    a,b=edge.T
    edges0=v[b]-v[a]
    lengths=edges0.norm(dim=-1).clamp_min(.05)
    i,j,k=gpu(mesh.faces,torch.long).T
    normal0=torch.linalg.cross(v[j]-v[i],v[k]-v[i])
    area0=normal0.norm(dim=-1).clamp_min(.02)
    unit_normal=normal0/area0[:,None]
    t,nb,_=p0.shape
    chains=[j for j,n in enumerate(skin.names) if n.startswith(("Shin.","Foot.","Lower.","Pastern.","Hoof."))]
    rigid_joints=[j for j,n in enumerate(skin.names) if n.startswith(("Wheel.","Detail."))]
    def param(x):
        return torch.zeros_like(x,requires_grad=True)
    offset,q,shape,weight=param(p0),param(p0),param(v),param(w0)
    variables=[offset,q,weight]
    rates=[.32,.014,.045]
    if learn_rest:
        variables.append(shape)
        rates.append(.08)
    if polish:
        rates=[.022,.0012,.012,.017][:len(variables)]
    if precise:
        if not polish:raise ValueError("A precise pass requires a fitted rig")
        rates=[.008,.00042,.005,.009][:len(variables)]
    if settle:
        if not precise:raise ValueError("Settling requires a precise pass")
        rates=[.00077,.000034,.00082,.0016][:len(variables)]
    opt=torch.optim.Adam([dict(params=[p],lr=rate) for p,rate in zip(variables,rates)])
    history=[]
    best=None

    def evaluate():
        rot=quaternion_step(q)@r0
        pos=p0+offset
        if chains:
            resolved={}
            for j in chains:
                parent=skin.parents[j]
                base=resolved.get(parent,pos[:,parent])
                resolved[j]=base+rot[:,parent]@(pivot[j]-pivot[parent])
            pos=pos.clone()
            for j,x in resolved.items():
                pos[:,j]=x
        rest=v+(shape if shape_filter is None else shape_filter(shape))
        weights=(logw+weight).softmax(dim=1)
        # Disallow new influences on a vertex. Top four links stay fixed.
        weights=weights*(w0>0)
        weights=weights/weights.sum(1,keepdim=True)
        local=rest[:,None]-pivot[ids]
        combined=rot[:,ids]
        parts=(combined@local[None,:,:,:,None]).squeeze(-1)+pos[:,ids]
        xyz=(parts*weights[None,:,:,None]).sum(2)
        return xyz,rot,pos,rest,weights,combined

    def fold_penalty(positions,avg):
        normals=torch.linalg.cross(positions[:,j]-positions[:,i],positions[:,k]-positions[:,i])
        with torch.no_grad():
            field=(avg[:,i]+avg[:,j]+avg[:,k])/3
            expected=(field@unit_normal[None,:,:,None]).squeeze(-1)
            expected=torch.nn.functional.normalize(expected,dim=-1)
        signed=(normals*expected).sum(-1)
        scale=area0.clamp_min(.12)
        deficit=(.57*area0-signed).relu()
        return (deficit.square()/scale).sum(),(signed<0).sum()

    if polish:
        with torch.no_grad():
            base=evaluate()[0]
            base_edges=base[:,b]-base[:,a]
            base_length=base_edges.norm(dim=2)
            base_normals=torch.linalg.cross(base[:,j]-base[:,i],base[:,k]-base[:,i])
            base_area=base_normals.norm(dim=2)
            base_direction=base_normals/base_area.clamp_min(.01)[:,:,None]

    for it in range(iterations+1):
        frac=it/iterations
        for g,rate in zip(opt.param_groups,rates):
            g["lr"]=rate*(.055+.945*(1-frac)**1.25)
        xyz,rot,pos,rest,weights,combined=evaluate()
        pressure=min(1.,max(0.,(frac-.38)*2.5))
        if polish:pressure=1.6+frac*.4
        if precise:pressure=2.2+frac*.8
        if settle:pressure=2.93+frac*.07
        current=xyz.detach().contiguous()
        gradient,scores=model.forces(current,limit=1.2 if polish else 6.-4.7*frac,fine=pressure,per_view=True)
        score=scores.mean()
        if balance:
            if view is None:
                view=int(scores.amin(0).argmin().item())
            gains=focus_gain(scores,view,balance)
            extra,_=model.forces(current,limit=2.,fine=1.5,indices=[view])
            gradient.add_(extra*gains/model.views)
        # Penalize distortion relative to the bind surface, with a stiffer barrier
        # at severe collapse or stretch. Rigid motion costs nothing.
        edges=xyz[:,b]-xyz[:,a]
        bind_edge=rest[b]-rest[a]
        distance=edges.norm(dim=-1)
        rest_length=bind_edge.norm(dim=-1).clamp_min(.05)
        error=(distance-rest_length).abs()
        extreme=(error-.22*rest_length).relu()
        stretch=(.029*error.square()+.27*extreme.square()).sum()
        # ARAP target rotations are held constant in the local step.
        with torch.no_grad():
            avg=(combined*weights[None,:,:,None,None]).sum(2)
            predicted=((avg[:,a]+avg[:,b])*.5@bind_edge.detach()[None,:,:,None]).squeeze(-1)
        rigid=.019*(edges-predicted).square().sum()
        fold,flipped=fold_penalty(xyz,avg)
        rest_area=(torch.linalg.cross(rest[j]-rest[i],rest[k]-rest[i])*unit_normal).sum(-1)
        bind_fold=((.65*area0-rest_area).relu().square()/area0.clamp_min(.12)).sum()
        barrier=(.55+1.5*frac)*fold+t*bind_fold*.5
        acc=xyz.roll(1,0)+xyz.roll(-1,0)-2*xyz
        temporal=.019*acc.square().sum()
        skin_reg=.006*(weights-w0).square().sum()*t
        smoothing=t*(.048*(shape[b]-shape[a]).square().sum()+
                     .20*((rest_length-lengths).abs()-.19*lengths).relu().square().sum()+
                     .002*shape.square().sum())
        prior=.012*offset.square().sum()+1.1*q.square().sum()
        regularizer=stretch+rigid+temporal+smoothing+prior+skin_reg+barrier
        if polish:
            # Stay close to the already verified silhouette and the local
            # metric of the posed mesh, including its initial bends.
            diff=xyz-base
            strain=(distance-base_length).abs()
            normals=torch.linalg.cross(xyz[:,j]-xyz[:,i],xyz[:,k]-xyz[:,i])
            signed=(normals*base_direction).sum(-1)
            deficit=(.63*base_area-signed).relu()
            barrier=(deficit.square()/base_area.clamp_min(.1)).sum()
            flipped=(signed<0).sum()
            motion=diff.roll(-1,0)+diff.roll(1,0)-2*diff
            regularizer=(.013*strain.square().sum()+.012*(edges-base_edges).square().sum()+
                         .46*(strain-.16*base_length).relu().square().sum()+
                         .003*diff.square().sum()+.006*motion.square().sum()+
                         .13*smoothing+1.6*barrier+.9*t*bind_fold+.4*skin_reg)
            if precise:
                regularizer=.50*regularizer+.95*barrier+.45*t*bind_fold
            if subdivided:
                upper=torch.maximum(1.82*rest_length,base_length*1.04*rest_length/lengths)
                lower=torch.minimum(.54*rest_length,base_length*.96*rest_length/lengths)
                violation=(distance-upper).relu()+(lower-distance).relu()
                regularizer=regularizer+8.*violation.square().sum()
            if settle:
                regularizer=.55*regularizer+.5*barrier+.45*t*bind_fold
        if clearance is not None:
            regularizer=regularizer+min(1.,.1+2*frac)*clearance(xyz)
        if polish or frac>=.40:
            if it%5==0 or it==iterations:
                contacts.refresh(xyz.detach().contiguous())
            regularizer=regularizer+(2.5 if polish else min(1.7,(frac-.4)*4))*contacts.loss(xyz)
        if it%10==0 or it==iterations:
            row=dict(iteration=it,peak=contacts.peak,crossings=contacts.total,flips=int(flipped.item()),mean=score.item(),max_stretch=(distance/rest_length).max().item(),
                     smooth=float(temporal.detach()),penalty=float(regularizer.detach()))
            row.update(minimum=scores.amin().item(),focused_view=view)
            history.append(row)
            tick([it,round(row["mean"],6),round(row["max_stretch"],2),round(row["penalty"]),row["flips"],contacts.peak,contacts.total])
            if not np.isfinite(row["penalty"]):
                raise ValueError("Nonfinite deformation")
            merit=row["mean"]-.000006*row["flips"]-.00012*min(contacts.peak,10)-.00000035*contacts.total
            if subdivided:
                # The subsequent subframe pass can resolve isolated crossings.
                # Preserve the input if no better stable geometry appears.
                merit=row["mean"]-.00008*row["flips"]-.00005*contacts.peak-.000003*contacts.total
                if it and row["max_stretch"]>history[0]["max_stretch"]*1.1:merit-=1.
            elif polish:
                merit-=.003*(contacts.peak>0)+.00003*contacts.peak
            elif frac<.40:merit-=1.
            if balance:
                # The reported scores stay uniformly weighted across all views.
                merit+=.042*(row["minimum"]-history[0]["minimum"])
                if row["mean"]<history[0]["mean"]-.0004:merit-=1.
            if best is None or merit>best[0]:
                best=(merit,[x.detach().cpu().double().numpy() for x in (rot,pos,rest,weights)])
        if it==iterations:break
        opt.zero_grad(set_to_none=True)
        torch.autograd.backward((xyz,regularizer),(gradient,torch.ones_like(regularizer)))
        if rigid_joints:
            offset.grad[:,rigid_joints]=0
            q.grad[:,rigid_joints]=0
            if learn_rest:
                for rigid_index in rigid_joints:
                    shape.grad[ids[:,0]==rigid_index]=0
        opt.step()
    skin.world,skin.pos,rest,skin.weights=best[1]
    result=mesh.copy()
    result.vertices=rest
    if not result.is_volume:
        raise ValueError("Invalid refined volume")
    return result,skin,history


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("names",nargs="+")
    parser.add_argument("--version",required=True)
    parser.add_argument("--steps",type=int,default=160)
    parser.add_argument("--export",action="store_true")
    parser.add_argument("--centred",action="store_true")
    parser.add_argument("--horse",action="store_true")
    parser.add_argument("--fixed",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    for name in args.names:
        t=time.monotonic()
        def tick(msg):
            print(name,round(time.monotonic()-t,1),msg,flush=True)
        dest=output_folder(args.version,name)
        if (dest/"report.json").is_file():raise FileExistsError(dest)
        dest.mkdir(exist_ok=True,parents=True)
        unit,seq,lib,clouds,bind,ang,step,prev=prepare(name,tick,args.centred)
        if args.horse:bind=0
        m=cached_surface(lib,seq,bind,ang,step*.60)
        seed=dest/"seed.npz"
        if not seed.exists():
            skin=fit(unit,m,clouds,bind,tick,args.horse)
            skin.save(seed)
        else:
            skin=Skin.load(seed)
        if (dest/"history.json").exists():
            with np.load(dest/"surface.npz") as packed:
                if not np.array_equal(m.faces,packed["f"]):
                    raise ValueError("Cached topology changed. Use a new version.")
                m.vertices=packed["v"]
            skin=Skin.load(dest/"skin.npz")
        else:
            m,skin,history=optimize(seq,m,skin,ang,tick,args.steps,not args.fixed)
            np.savez(dest/"surface.npz",v=m.vertices,f=m.faces)
            skin.save(dest/"skin.npz")
            save(dest/"history.json",history)
        if args.export:
            from refine_export import export
            export(unit,seq,lib,ang,bind,m,skin,prev,dest,tick)
        del seq,clouds


if __name__=="__main__":
    main()