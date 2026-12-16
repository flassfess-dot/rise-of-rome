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


@torch.no_grad()
def optimize(seq,mesh,skin,original,weights,points,selected,steps,cap,log,focus=False,constant=False,margin=.0007,detector=detect,
             target=None):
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
    if target is not None:
        if focus or constant:raise ValueError("Choose only one type of emphasis")
        _,baseline=model.forces(gpu(target),per_view=True)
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
        if target is not None:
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
            if not i:old=score.clone() if target is None else baseline
            mean=float(score.mean())
            row=dict(step=i,mean=mean,low=float(score.min()),hits=len(contacts),
                     worse=int((score<old).sum()),change=float(length(cur-start).max()))
            history.append(row)
            merit=mean-.00001*len(contacts)
            if target is not None:
                row["loss"]=float((score-old).min())
                merit-=.003*float((old-score).relu().sum())+.000001*row["worse"]
            if best is None or merit>best[0]:best=merit,cur.clone(),i
            if i%100==0 or i==steps:log(row)
        if i==steps:break
        g=(a.transpose(-1,-2)@grad[...,None])[...,0]
        g=corrections(proj if i%3==0 else w.T,g)
        u=g/length(g).clamp_min(.0025)
        cur=clip(cur-u*(.012*(1-frac)**1.55+.00008))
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


def fit(row,unit,dest,steps,cap,focus=False,margin=.0007):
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
    hull=hull_check=None
    detector=detect
    if name=="trireme":
        from refine_silhouette_basis import FixedHull
        hull=FixedHull(mesh,skin,active)
        if np.any(orig[:,hull.rigid]):raise ValueError("Reference hull changes")
        detector=hull.contacts
    proposal,history,best,k=optimize(seq,mesh,skin,orig,w,old,active,steps,cap,log,focus,constant,margin,detector)
    torch.cuda.empty_cache()
    metadata=read(src/"corrective.json") if existing else {}
    contact=(metadata.get("interval") or metadata.get("coverage") or {}).get("times",[])
    times=windows(np.array(contact)[:,None],seq.period) if contact else []
    rigid=None
    if metadata.get("attachment",{}).get("kind")=="basket":
        from refine_attachment import frozen_groups
        rigid,_=frozen_groups(mesh,skin,orig,metadata["attachment"])
    for attempt in range(9):
        q,xyz,checks=guard(mesh,skin,proposal,log,reference=orig,gradual=True,pinned=~active,constant=constant,detector=detector)
        if constant and np.any(q!=q[:1]):raise ValueError("Inconsistent static corrections")
        if not np.array_equal(q[:,~active],orig[:,~active]):raise ValueError("Changed fixed control")
        torch.cuda.empty_cache()
        hit=sweep(k,mesh,skin,q,128)
        local=sweep(k,mesh,skin,q,1024,times=times) if len(times) else np.empty((0,3),int)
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
        if not len(hit) and not len(bad):break
        affected=np.union1d(mesh.faces[hit[:,1:]].ravel(),bad)
        if attempt:affected=np.unique(mesh.faces[np.isin(mesh.faces,affected).any(1)])
        log("local recovery",attempt,len(hit),len(affected))
        mask=np.zeros(len(active),bool)
        mask[affected]=True
        falloff=soften(gpu(mesh.faces,torch.long),gpu(mask,torch.bool),6).cpu().numpy()
        proposal=orig+(q-orig)*falloff[None,:,None]
        active[affected]=False
    else:raise ValueError("Repeated contact")
    if not np.isfinite(q).all() or np.array_equal(q,orig):raise ValueError("No valid change")
    dest.mkdir(parents=True,exist_ok=False)
    np.savez(dest/"correction.npz",base=mesh.vertices,shape=q,weights=w,points=xyz,scale=scale)
    proof=dict(source=row[-1],rig=src.parent.name,rigid_check=proof,hull_check=hull_check,original=sha(src/"walk.glb"),
               correction=sha(dest/"correction.npz"),steps=steps,cap=cap,focus=focus,margin=margin,constant=constant,best=best,history=history,
               checks=checks,samples=128*seq.period,local=len(times),protected=int((~active).sum()),
               seconds=time.monotonic()-start,maximum=float(np.max(np.linalg.norm(xyz-old,axis=2))))
    save(dest/"fit.json",proof)
    log("bounded fit ready",proof["maximum"],len(times))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("baseline")
    parser.add_argument("output")
    parser.add_argument("names",nargs="+")
    parser.add_argument("--focus",action="store_true")
    parser.add_argument("--margin",type=float,default=.0007)
    parser.add_argument("--steps",type=int,default=300)
    parser.add_argument("--cap",type=float,default=.48)
    args=parser.parse_args()
    if not 0<=args.margin<=.01:parser.error("Check margin")
    if args.steps<10 or not 0.<args.cap<1.:parser.error("Check steps or cap")
    light()
    units=discover(ASSETS)
    cases={row[0]:row for row in entries(args.baseline)[1]}
    for name in args.names:
        row=cases[name]
        dest=output_folder(args.output,name)
        if dest.exists():
            proof=read(dest/"fit.json")
            if (proof.get("margin",.0007)!=args.margin or proof.get("focus",False)!=args.focus or proof["source"]!=row[-1] or proof["steps"]!=args.steps or proof["cap"]!=args.cap
                    or proof["correction"]!=sha(dest/"correction.npz")):raise ValueError("Conflicting prior solution")
            print("already fitted",name,flush=True)
            continue
        fit(row,units[name],dest,args.steps,args.cap,args.focus,args.margin)
        torch.cuda.empty_cache()