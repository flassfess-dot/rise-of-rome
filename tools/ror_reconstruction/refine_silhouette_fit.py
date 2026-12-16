"""Refit only editable corrective controls on a verified rig using true silhouette edges."""
import argparse
import json
import time

import numpy as np
import torch

from night_worker import save,sha
from refine_asset_diagnose import entries
from refine_cart_views import light
from refine_contact import detect
from refine_contours import Silhouettes,gpu
from refine_correct import schedule,corrections
from refine_fit import Skin
from refine_guard_correct import guard,soften
from refine_impact import sweep,windows
from refine_polish import load_surface
from refine_source import ASSETS,PixelCentre,discover,output_folder
from refine_subframe import affine
from refine_suite import verified


def length(t):
    return t.norm(dim=-1,keepdim=True)


def bound(t,r):
    return t*(r/length(t).clamp_min(.000001)).clamp_max(1.)


def editable(vertices,points,original,roles=None):
    moving=np.ptp(points,axis=0).max(1)>.0005
    if roles is None:
        return moving&np.any(original!=0,axis=(0,2))
    horse=np.char.startswith(roles,"Horse")
    driver=(roles=="Driver")&(vertices[:,2]>122.)
    if not horse.any() or not driver.any():raise ValueError("Incomplete chariot")
    return moving&(horse|driver)


def metric(model,base,ref,trial,active,rest,gain=0.):
    adj=torch.zeros_like(trial)
    votes=torch.zeros_like(trial[:,:,:1],dtype=torch.int32)
    count=len(model.faces)
    model.k.call("fit_metric",count,1,len(trial),base,ref,trial,model.faces,active,
                 adj,votes,model.n,count,int(rest),.247,.522,float(gain))
    return adj/votes.clamp_min(1)


def constrain(faces,weights,contacts,budget,delta):
    # Only reduce the radius of time controls influencing the conflicting faces.
    if not len(contacts):return
    t,first,second=contacts.T
    vertices=faces[torch.stack([first,second],1)].long().reshape(len(t),6)
    row,slot=torch.where(weights[t]>1.e-6)
    index=(slot[:,None]*budget.shape[1]+vertices[row]).flatten().unique()
    cap=budget.view(-1)
    cap[index]=torch.minimum(cap[index],.42*length(delta.reshape(-1,3)[index]).flatten())


def temporal_step(cur,start,step,strength):
    """Cyclic diffusion towards a smoother version of the previous residual."""
    if not 0.<strength<=40. or not 0.<step<.013:raise ValueError("Check temporal step")
    diff=cur-.78*start
    # Stable, symmetric update including the last-to-first interval.
    return cur+(step*strength)*(diff.roll(-1,0)+diff.roll(1,0)-2.*diff)


@torch.no_grad()
def optimize(seq,mesh,skin,original,weights,points,selected,steps,cap,log,focus=False,constant=False,margin=.0007,detector=detect,
             target=None,smoothing=0.,target_scores=None):
    model=Silhouettes(seq,30,mesh)
    field=affine(skin,1)
    a=field[...,:3].contiguous()
    x=gpu(mesh.vertices)
    base=(a@x[None,:,:,None])[...,0]+field[...,3]
    live=gpu(selected,torch.int32)
    height=(base[:,:,2]-base[:,:,2].amin(1,keepdim=True)).amin(0)
    caps=(.265+.726*(height/4.).clamp(0,1))[None,:,None]
    start=gpu(original)
    caps=torch.maximum(caps,length(start))
    budget=(live[None,:,None]*float(cap)).expand_as(caps).contiguous()
    reference=x+start
    w=gpu(weights)
    proj=(w.T@w+.055*torch.eye(len(start),device=w.device)).inverse()@w.T
    def pose(q):
        return (base+(a@corrections(w,q)[...,None])[...,0]).contiguous()
    initial=pose(start)
    if np.max(abs(initial.cpu().numpy()-points))>.001:raise ValueError("Incorrect baseline trajectory")
    def clip(q):
        if constant:q=q.mean(0,keepdim=True).expand_as(q)
        radii=budget.amin(0,keepdim=True) if constant else budget
        return start+bound(bound(q,caps)-start,radii)
    priority=None
    compare=target is not None or target_scores is not None
    if smoothing and (not compare or not np.array_equal(weights,np.eye(len(points)))):
        raise ValueError("Smoothing requires phase offsets")
    if compare:
        if focus or constant:raise ValueError("Choose only one type of emphasis")
        if target_scores is None:
            _,baseline=model.forces(gpu(target),per_view=True)
        else:
            # A reference with different connectivity cannot use this mesh's index buffer.
            baseline=gpu(target_scores)
            if (target is not None or baseline.shape!=(seq.period,32) or not torch.isfinite(baseline).all()
                    or baseline.min()<0. or baseline.max()>1.):
                raise ValueError("Expected a complete alternative silhouette reference")
        priority=torch.ones_like(baseline)
    cur=start.clone()
    best=None
    history=[]
    for i in range(steps+1):
        frac=i/steps
        p=pose(cur)
        if i%10==0 or i==steps:
            contacts=detector(model.k,p,model.faces)
            if not i and len(contacts):raise ValueError("Contacts in source keys")
            if len(contacts):
                constrain(model.faces,w,contacts,budget,cur-start)
                cur=clip(cur)
                p=pose(cur)
        grad,score=model.forces(p,limit=1.,fine=2.37+1.63*(1.-(1.-frac)**1.9),per_view=True,priority=priority)
        if compare:
            # A soft floor per camera and phase. A single set of corrections
            # serves all directions. Scores are always unweighted.
            priority=.70*priority+.30*(1.+((baseline+margin-score)*16500.).clamp(0.,18.))
        if focus:
            # Keep the weakest direction from being drowned out by the other 31.
            if not i:
                ref=score.clone()
                worst=int(ref.min(0).values.argmin())
                gap=(ref.median(1).values-ref[:,worst]-.02).clamp(0,1.)
            side,_=model.forces(p,limit=1.5,fine=2.28+1.72*(1-(1.-frac)**1.85),indices=[worst])
            down=(ref[:,worst]-score[:,worst]+margin).clamp_min(0.)
            gain=(gap*25.+down*1200.).clamp_max(25.)
            grad+=side*(gain/32.)[:,None,None]
        if i%10==0 or i==steps:
            if not i:old=baseline if compare else score.clone()
            mean=float(score.mean())
            row=dict(step=i,mean=mean,low=float(score.min()),hits=len(contacts),
                     worse=int((score<old).sum()),change=float(length(cur-start).max()))
            history.append(row)
            merit=mean-.00001*len(contacts)
            if compare:
                row["loss"]=float((score-old).min())
                merit-=.003*float((old-score).relu().sum())+.000001*row["worse"]
            if best is None or merit>best[0]:best=merit,cur.clone(),i
            if i%100==0 or i==steps:log(row)
        if i==steps:break
        g=(a.transpose(-1,-2)@grad[...,None])[...,0]
        g=corrections(proj if i%3==0 else w.T,g)
        u=g/length(g).clamp_min(.0025)
        step=.012*(1-frac)**1.55+.00008
        cur=cur-u*step
        if smoothing:cur=temporal_step(cur,start,step,smoothing)
        cur=clip(cur)
        # Resist both local collapse and excessive stretching. Smooth the change,
        # not the original details. Enforce the metric again on the posed mesh.
        cur+=bound(metric(model,x,reference,x+cur,live,True,.0026*(1.-frac)**2),.05)
        if i%2==0 or i>steps*.84:
            posed=pose(cur)
            shift=metric(model,base,initial,posed,live,False)
            h=posed-base
            d=h.roll(-1,0)+h.roll(1,0)-2*h
            shift+=.34*(d-bound(d,.593))
            cur+=bound(corrections(proj,(a.transpose(-1,-2)@shift[...,None])[...,0]),.05)
        cur=clip(cur)
    return best[1].cpu().numpy(),history,best[2],model.k


def read(path):
    return json.loads(path.read_bytes())


def inputs(row,unit):
    name=row[0]
    parent=output_folder(row[1],name)
    chariot=(parent/"colour.json").is_file()
    src=parent
    if chariot:
        colour=read(parent/"colour.json")
        src=output_folder(colour["rig"],name)
        if colour["geometry"]!=sha(src/"walk.glb"):raise ValueError("Incorrect painted geometry")
    elif (parent.parent.with_name(parent.parent.name+"_clock.json").is_file() and
          not (parent/"report.json").is_file()):
        # A re-timed file has a new hash but inherits its original verified geometry.
        clock=read(parent.parent.with_name(parent.parent.name+"_clock.json"))
        prior=clock["models"][name]
        table,=[f for f in parent.parent.parent.glob("*_status.csv") if sha(f)==clock["source"]]
        original={r[0]:r for r in entries(table.name.removesuffix("_status.csv"))[1]}[name]
        src=output_folder(original[1],name)
        if (not prior["changed"] or prior["result"]!=row[-1] or prior["source"]!=sha(src/"walk.glb")):
            raise ValueError("Unmatched clock")
    if row[-1]!=sha(parent/("assembly.glb" if chariot else "walk.glb")) or not verified(src):
        raise ValueError("Changed source or rig")
    seq=PixelCentre(unit)
    report=read(src/"report.json")
    if (report["angle"]!=30 or report["registration"]!=json.loads(json.dumps(seq.manifest()))
            or seq.period*32!=int(row[3])):raise ValueError("Different clip or camera")
    return src,seq,chariot


def restore_phases(faces,q,reference,phases,protected,iteration,*,relaxed=False):
    """Pin only the keys responsible for a lost edge, then taper in space and time."""
    if protected.shape!=q.shape[:2] or protected.dtype!=bool or q.shape!=reference.shape:
        raise ValueError("Check phase mask")
    fade=np.ones(q.shape[:2],np.float32)
    fixed=protected.copy()
    for i,vertices in phases.items():
        ids=sorted(vertices)
        mask=np.zeros(q.shape[1],bool)
        mask[ids]=True
        field=soften(faces,torch.as_tensor(mask,device=faces.device),min(5,2+iteration)).cpu().numpy()
        fixed[i,ids]=True
        for offset in range(-1,2):
            t=(i+offset)%len(q)
            fade[t]=np.minimum(fade[t],field+(1.-field)*(.69*abs(offset)))
    if np.array_equal(fixed,protected):raise ValueError("Exhausted phase rollback")
    fade[fixed]=0.
    return reference+(q-reference)*fade[:,:,None],protected if relaxed else fixed


def phase_reference(row,previous,src,base,scale,w,orig,active):
    """Expand only a previously verified clip. Preserve the editable set of its source."""
    from refine_correct import phase_schedule
    if row[0]!=previous[0]:raise ValueError("Different unit")
    parent=output_folder(previous[1],row[0])
    record=read(parent/"result.json")
    files=record["files"]
    if (record["name"]!=row[0] or record["source"]!=row[-1] or record["rig"]!=src.parent.name
            or record["parent"]!=row[1] or files["walk.glb"]!=previous[-1]
            or "correction.npz" not in files or "scores.json" not in files
            or any(sha(parent/f)!=h for f,h in files.items())):
        raise ValueError("Different prior surface")
    with np.load(parent/"correction.npz") as data:
        if (not np.array_equal(data["base"],base) or data["scale"]!=scale or
                not np.array_equal(data["weights"],w) or data["shape"].shape!=orig.shape
                or not np.array_equal(data["shape"][:,~active],orig[:,~active])):
            raise ValueError("Different pose basis")
        initial=corrections(gpu(w),gpu(data["shape"])).cpu().numpy()
        old=data["points"]
    meta=dict(version=previous[1],digest=previous[-1],record=sha(parent/"result.json"))
    return old,initial,phase_schedule(len(w),len(w)),meta


def fit(row,unit,dest,steps,cap,focus=False,margin=.0007,previous=None,smoothing=0.,retry=None,relaxed=False,search=False,restore=None,threshold=0.):
    start=time.monotonic()
    name=row[0]
    def log(*a):print(name,round(time.monotonic()-start,1),*a,flush=True)
    src,seq,chariot=inputs(row,unit)
    scale=seq.orbit.meters_per_pixel
    mesh=load_surface(src,scale)
    skin=Skin.load(src/"skin.npz")
    from refine_silhouette_basis import STATIC,initialize
    existing=(src/"correction.npz").is_file()
    constant=not existing and name in STATIC
    if existing:
        with np.load(src/"correction.npz") as pack:
            old,orig,w=pack["points"],pack["shape"],pack["weights"]
            if (not np.array_equal(pack["base"],mesh.vertices) or pack["scale"]!=scale or
                    not np.array_equal(w,schedule(seq.period,len(orig)))):raise ValueError("Check pose basis")
        roles=None
        if chariot:
            with np.load(src/"standing.npz") as pack:roles=pack["roles"]
        active=editable(mesh.vertices,old,orig,roles)
    else:
        basis,active=initialize(src,mesh,scale,skin)
        old,orig,w=basis["points"],basis["shape"],basis["weights"]
    keywise=previous is not None
    seed=None
    if keywise:
        if chariot or constant or focus:raise ValueError("Not a phase-refinement rig")
        old,orig,w,seed=phase_reference(row,previous,src,mesh.vertices,scale,w,orig,active)
    hull=hull_check=None
    detector=detect
    if name=="trireme":
        from refine_silhouette_basis import FixedHull
        hull=FixedHull(mesh,skin,active)
        if np.any(orig[:,hull.rigid]):raise ValueError("Reference hull changes")
        detector=hull.contacts
    probe=None
    if retry is not None:
        from refine_phase_repair import Probe
        from refine_contours import Kernels
        prior=read(retry/"fit.json")
        if (not keywise or prior["phase_reference"]!=seed or prior["source"]!=row[-1] or
                prior["original"]!=sha(src/"walk.glb") or prior["correction"]!=sha(retry/"correction.npz")
                or (prior["steps"],prior["cap"],prior["margin"],prior.get("smoothing",0.))!=(steps,cap,margin,smoothing)):
            raise ValueError("Check phase retry")
        probe=Probe(seq,mesh,seed)
        with np.load(retry/"correction.npz") as p:
            if not np.array_equal(p["weights"],w):raise ValueError("Check phase controls")
            proposal=p["shape"]
        history,best,k=prior["history"],prior["best"],Kernels()
    else:
        proposal,history,best,k=optimize(seq,mesh,skin,orig,w,old,active,steps,cap,log,focus,constant,margin,detector,
                                         target=old if keywise else None,smoothing=smoothing)
    torch.cuda.empty_cache()
    metadata=read(src/"corrective.json") if existing else {}
    contact=(metadata.get("interval") or metadata.get("coverage") or {}).get("times",[])
    times=windows(np.array(contact)[:,None],seq.period) if contact else []
    rigid=None
    if metadata.get("attachment",{}).get("kind")=="basket":
        from refine_attachment import frozen_groups
        rigid,_=frozen_groups(mesh,skin,orig,metadata["attachment"])
    pinned=np.broadcast_to(~active,orig.shape[:2]).copy() if probe else ~active
    if restore:
        if not probe or not keywise:raise ValueError("Contact repair requires a prior verified fit")
        for t,vertices in restore.items():
            if not (0<=t<len(w) and len(vertices)>=3 and min(vertices)>=0 and max(vertices)<len(active)):
                raise ValueError("Invalid contact patch")
        proposal,pinned=restore_phases(gpu(mesh.faces,torch.long),proposal,orig,restore,pinned,1)
    local_search=None
    if threshold:
        from refine_phase_search import Search
        if not (probe and search and not restore and 0.<threshold<=1.):
            raise ValueError("Targeted refinement requires an independent verified probe")
        if sha(retry/"projected.npy")!=prior["recovery"]["projected"]:raise ValueError("Changed source scores")
        probe.score=np.load(retry/"projected.npy")
        keys=np.flatnonzero((probe.score<threshold).any(axis=0))
        if not 0<len(keys)<=12:raise ValueError("Targeted refinement requires one to twelve weak keys")
        probe.phases={int(i):set() for i in keys}
        local_search=Search(probe,mesh,skin,orig,cap)
        proposal,changed=local_search.adjust(proposal,pinned,0,threshold=threshold)
        log("refined",sorted(changed))
        if not changed:raise ValueError("No improvements to weak keys")
    for attempt in range(10 if search else 9):
        q,xyz,checks=guard(mesh,skin,proposal,log,reference=orig,gradual=True,pinned=pinned,constant=constant,detector=detector,keywise=keywise)
        if constant and np.any(q!=q[:1]):raise ValueError("Inconsistent static corrections")
        if (not np.array_equal(q[:,~active],orig[:,~active])
                or (probe and not np.array_equal(q[pinned],orig[pinned]))):raise ValueError("Changed fixed control")
        torch.cuda.empty_cache()
        hit=sweep(k,mesh,skin,q,128,keywise=keywise)
        local=sweep(k,mesh,skin,q,1024,times=times,keywise=keywise) if len(times) else np.empty((0,3),int)
        proof=None
        if rigid is not None:
            from refine_impact import split_rigid
            hit,whole=split_rigid(mesh,skin,q,hit,rigid)
            local,fine=split_rigid(mesh,skin,q,local,rigid)
            proof=dict(source=contact,check=sorted({int(t)*8 for t in whole}|set(map(int,fine))))
            log("rigid body candidates for Blender",proof["check"])
        hit=np.vstack([hit,local])
        if hull:
            if np.any(q[:,hull.rigid]):raise ValueError("Altered hull")
            keep,hull_check=hull.check(hit)
            log("rigid hull",hull_check)
            hit=hit[keep]
        bad=np.flatnonzero(np.max(np.linalg.norm(xyz-old,axis=2),axis=0)>cap+.0002)
        lost=np.empty(0,int)
        if not len(hit) and not len(bad) and probe is not None:
            lost=probe.inspect(q)
            check=probe.history[-1]
            log("projection",check["better"],check["worse"],check["lowest"],len(lost))
            if len(lost) and not active[lost].any():raise ValueError("No matching moving vertex")
        if not len(hit) and not len(bad) and not len(lost):break
        if len(lost):
            if search and len(probe.phases)<=12:
                from refine_phase_search import Search
                if local_search is None:local_search=Search(probe,mesh,skin,orig,cap)
                proposal,changed=local_search.adjust(q,pinned,attempt)
                check["adjusted"]=sorted(changed)
                log("revisited",sorted(changed))
                if changed:continue
            proposal,pinned=restore_phases(gpu(mesh.faces,torch.long),q,orig,probe.phases,pinned,attempt,relaxed=relaxed)
            log("phase recovery",attempt,len(probe.phases),len(lost))
            continue
        affected=np.union1d(mesh.faces[hit[:,1:]].ravel(),bad)
        if attempt:affected=np.unique(mesh.faces[np.isin(mesh.faces,affected).any(1)])
        log("local recovery",attempt,len(hit),len(affected))
        mask=np.zeros(len(active),bool)
        mask[affected]=True
        falloff=soften(gpu(mesh.faces,torch.long),gpu(mask,torch.bool),6).cpu().numpy()
        proposal=orig+(q-orig)*falloff[None,:,None]
        active[affected]=False
        if probe:pinned[:,affected]=True
        else:pinned=~active
    else:
        if len(lost):raise ValueError(f"{check['worse']} projections still below previous silhouette")
        if len(hit):raise ValueError(f"{len(hit)} remaining intermediate contacts")
        raise ValueError(f"Unresolved displacement limit on {len(bad)} vertices")
    if not np.isfinite(q).all() or np.array_equal(q,orig):raise ValueError("No valid change")
    dest.mkdir(parents=True,exist_ok=False)
    np.savez(dest/"correction.npz",base=mesh.vertices,shape=q,weights=w,points=xyz,scale=scale)
    proof=dict(source=row[-1],rig=src.parent.name,rigid_check=proof,hull_check=hull_check,original=sha(src/"walk.glb"),
               correction=sha(dest/"correction.npz"),steps=steps,cap=cap,focus=focus,margin=margin,constant=constant,best=best,history=history,
               checks=checks,samples=128*seq.period,local=len(times),protected=int((~active).sum()),
               seconds=time.monotonic()-start,maximum=float(np.max(np.linalg.norm(xyz-old,axis=2))))
    if keywise:
        proof.update(phase_reference=seed,smoothing=smoothing)
    if probe is not None:
        np.save(dest/"projected.npy",probe.score)
        proof.update(recovery=dict(input=sha(retry/"fit.json"),version=retry.parent.name,history=probe.history,relaxed=relaxed,search=search,restore=restore,threshold=threshold,
                                   projected=sha(dest/"projected.npy")))
    save(dest/"fit.json",proof)
    log("bounded fit ready",proof["maximum"],len(times))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("baseline")
    parser.add_argument("output")
    parser.add_argument("names",nargs="+")
    parser.add_argument("--previous")
    parser.add_argument("--smoothing",type=float,default=0.)
    parser.add_argument("--focus",action="store_true")
    parser.add_argument("--margin",type=float,default=.0007)
    parser.add_argument("--steps",type=int,default=300)
    parser.add_argument("--cap",type=float,default=.48)
    args=parser.parse_args()
    if not 0<=args.smoothing<=40. or (args.smoothing and not args.previous):parser.error("Check smoothing")
    if not 0<=args.margin<=.01:parser.error("Check margin")
    if args.steps<10 or not 0.<args.cap<1.:parser.error("Check steps or cap")
    light()
    units=discover(ASSETS)
    cases={row[0]:row for row in entries(args.baseline)[1]}
    prior={r[0]:r for r in entries(args.previous)[1]} if args.previous else {}
    for name in args.names:
        previous=prior[name] if args.previous else None
        row=cases[name]
        dest=output_folder(args.output,name)
        if dest.exists():
            proof=read(dest/"fit.json")
            if (proof.get("phase_reference",{}).get("digest")!=(previous[-1] if previous else None)
                    or proof.get("smoothing",0.)!=args.smoothing or proof.get("margin",.0007)!=args.margin or proof.get("focus",False)!=args.focus or proof["source"]!=row[-1] or proof["steps"]!=args.steps or proof["cap"]!=args.cap
                    or proof["correction"]!=sha(dest/"correction.npz")):raise ValueError("Conflicting prior solution")
            print("already fitted",name,flush=True)
            continue
        fit(row,units[name],dest,args.steps,args.cap,args.focus,args.margin,previous,args.smoothing)
        torch.cuda.empty_cache()