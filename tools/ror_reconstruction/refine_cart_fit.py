"""Fit one smooth change to a rigid part in all registered views while protecting other objects."""
import argparse

import numpy as np
import torch
import trimesh

from night_worker import save,sha
from refine_cart_views import Evidence,FIXTURES,compact,light
from refine_contact import detect
from refine_contours import Kernels,edge_faces,gpu
from refine_source import output_folder
from refine_woodwork import CARTS


def basis(name,v,tag,detail=False):
    """Mirror lateral shifts, keep the seat and low mounting points stationary."""
    c=CARTS[name]
    x,y,z=v.T
    a=np.abs(x)
    side=np.ones_like(v)
    side[:,0]=np.clip(x/12.,-1.,1.)
    columns=[]
    def add(where,rows,sigma,falloff=1.):
        indices=np.flatnonzero(where)
        if not len(indices):return
        point=np.column_stack([a,y,z])[indices]
        delta=(point[:,None]-np.asarray(rows)[None])/sigma
        influence=np.exp(-.5*np.square(delta).sum(2))
        influence/=np.maximum(influence.sum(1,keepdims=True),.0001)
        w=np.zeros((len(v),len(rows)))
        w[indices]=influence
        w*=np.broadcast_to(falloff,(len(v),))[:,None]
        columns.append(w)
    def ramp(x):
        t=np.clip(x,0.,1.)
        return t*t*(3.-2.*t)
    outer=np.array([(0,c.tip),(c.width*.58,c.tip+6.),(c.width,c.shoulder-12.),
                    (c.width,c.shoulder+6.),(c.width,(c.shoulder+c.end)*.5),(c.width,c.end),(c.width,c.rear+3.)])
    rows=[(u,k,h) for h in np.linspace(c.z+4.,c.high,3) for u,k in outer]
    add(tag=="Body",rows,[18.,15.,20.] if detail else [22.,21.,28.],ramp((z-c.z+2.5)/(28. if detail else 38.)))
    add((tag=="Frame")&(z>c.z),[(39,-80,98),(40,-46,90),(39,-15,85),
        (36,6,75),(38,23,65),(32,30,54)],[22.,21.,18.] if detail else [28.,31.,23.],ramp((z-c.z)/24.)*ramp((y+93.)/25.))
    add(tag=="Rail",[(0,1,128),(19,2,127),(37,1,128),(56,12,124),(56,38,122),(56,57,117),
        (57,69,101),(29,4,91),(29,18,65)],[14.,15.,17.] if detail else [19.,25.,21.],ramp((z-c.z)/39.))
    # Each mount carries both finials. An affine shear along its height
    # alters the rake of the post without leaving a kink at the socket.
    for front,height in [(True,135.),(False,132.)]:
        post=np.isin(tag,["Upright","Trim"])&((y<53.)==front)
        trim=post&(tag=="Trim")
        u=(z-c.z)/(height-c.z)
        columns.append(np.column_stack([post*u,trim*np.maximum(0.,u-1.)]))
    matrix=np.concatenate(columns,axis=1)
    return matrix[:,np.max(matrix,axis=0)>1.e-6],side


def separating_planes(x,y):
    # Evaluate the candidate contact in the last safe pose. This preserves
    # the side of the separating plane when a proposed step went too far.
    e=x-x.roll(1,1)
    f=y-y.roll(1,1)
    u=torch.linalg.cross(e[:,0],e[:,1])
    v=torch.linalg.cross(f[:,0],f[:,1])
    normal=torch.cat([u[:,None],v[:,None],torch.linalg.cross(e[:,:,None],f[:,None]).flatten(1,2)],1)
    lengths=normal.norm(dim=2)
    normal=normal/lengths.clamp_min(1.e-9)[:,:,None]
    p=x@normal.transpose(1,2)
    q=y@normal.transpose(1,2)
    lo,hi=p.amin(1)-q.amax(1),q.amin(1)-p.amax(1)
    gap,k=torch.maximum(lo,hi).masked_fill(lengths<1.e-6,-1.e6).max(1)
    i=torch.arange(len(k),device=k.device)
    return normal[i,k]*torch.where(lo[i,k]>=hi[i,k],1.,-1.)[:,None],gap


def feasible(step,H,gap,cycles=32):
    """Project a displacement onto the separating half-spaces, retaining a small buffer."""
    if not len(gap):return step
    length=np.linalg.norm(H,axis=1)
    valid=length>1.e-7
    if not valid.any():return step
    H=H[valid]/length[valid,None]
    gap=gap[valid].clip(min=0.)
    floor=(np.minimum(.065,.75*gap)-gap)/length[valid]
    x=step.copy().reshape(-1)
    for _ in range(cycles):
        violation=floor-H@x
        i=np.argmax(violation)
        if violation[i]<.0001:break
        x+=H[i]*violation[i]
    return x.reshape(step.shape)


class Guard:
    def __init__(self,k,base,points,f,move,h,side):
        self.k=k
        # The unmodified animation was already validated. Check only pairs
        # involving altered parts, rejecting a candidate before it can tunnel.
        low=np.min(base[move],0)-26.
        high=np.max(base[move],0)+26.
        all_xyz=np.concatenate([base[None],points])
        allowed=np.all((all_xyz.min(0)[f].min(1)<=high)&(all_xyz.max(0)[f].max(1)>=low),axis=1)
        self.faces=gpu(f[allowed],torch.int32)
        self.active=gpu(move[f[allowed,0]],torch.bool)
        self.full=gpu(all_xyz)
        self.frames=set(range(0,len(self.full),7))
        self.test=self.full[sorted(self.frames)].contiguous()
        mat=np.zeros((len(move),h.shape[1]))
        mat[move]=h
        signs=np.ones_like(base)
        signs[move]=side
        self.signs=gpu(signs)
        self.h=gpu(mat)
        self.cache=None

    def offset(self,u):
        return self.signs*(self.h@u)

    def contacts(self,xyz):
        pairs=detect(self.k,xyz,self.faces)
        if not len(pairs):return pairs
        selected=self.active[pairs[:,1:]].any(1)
        return pairs[selected]

    def rows(self,xyz,pairs,step):
        t,a,b=pairs.T
        f,g=self.faces[a].long(),self.faces[b].long()
        x=xyz[t[:,None],f]
        y=xyz[t[:,None],g]
        axes,_=separating_planes(x,y)
        d=self.offset(step)
        lo=((x+d[f])*axes[:,None]).sum(2).argmin(1)
        hi=((y+d[g])*axes[:,None]).sum(2).argmax(1)
        j=torch.arange(len(lo),device=x.device)
        left,right=f[j,lo],g[j,hi]
        gap=((xyz[t,left]-xyz[t,right])*axes).sum(1)
        J=(self.h[left,:,None]*self.signs[left,None]-self.h[right,:,None]*self.signs[right,None])*axes[:,None]
        return J.flatten(1),gap

    def try_step(self,u,step):
        start=self.test+self.offset(u)
        original=step
        rows=[]
        gaps=[]
        if self.cache is not None:
            rows.append(self.cache[0])
            gaps.append(self.cache[1])
            step=gpu(feasible(step.cpu().numpy(),rows[0],gaps[0]))
        for repeat in range(7):
            pairs=self.contacts(start+self.offset(step))
            if not len(pairs):
                if rows:
                    H=np.vstack(rows)
                    q=np.concatenate(gaps)+H@step.flatten().cpu().numpy()
                    keep=(q<.25)&(q>=-1.e-5)
                    self.cache=H[keep][-600:],q[keep][-600:]
                return step,repeat
            J,g=self.rows(start,pairs,step)
            rows.append(J.cpu().numpy())
            gaps.append(g.cpu().numpy())
            x=feasible(original.cpu().numpy(),np.vstack(rows),np.concatenate(gaps))
            step=gpu(x*(.62**max(0,repeat-2)))
        self.cache=None
        return torch.zeros_like(step),7

    def check(self,u):
        return self.contacts(self.full+self.offset(u))


def clip_shape(base,current,proposal,h,side,f,step):
    """Project a violating step locally so a single thin rim cannot stop all other parts."""
    a,b,c=f.T
    normal=torch.linalg.cross(base[b]-base[a],base[c]-base[a])
    normal/=normal.square().sum(1,keepdim=True).clamp_min(1.e-12)
    start,end=torch.cat([a,b,c]),torch.cat([b,c,a])
    length=(base[end]-base[start]).norm(dim=1)
    def metric(q):
        ratio=(torch.linalg.cross(q[b]-q[a],q[c]-q[a])*normal).sum(1)
        edges=(q[end]-q[start]).norm(dim=1)/length
        return ratio,edges
    ratio,edge=metric(proposal)
    thin=torch.where(ratio<.68)[0]
    stretch=torch.where((edge<.81)|(edge>1.26))[0]
    far=torch.where((proposal-base).norm(dim=1)>13.6)[0]
    if not (len(thin) or len(stretch) or len(far)):return step
    previous,original=metric(current)
    rows=[]
    slack=[]
    def derivative(i,d):
        return h[i,:,None]*(side[i]*d)[:,None]
    if len(thin):
        i,j,k=f[thin].T
        n=normal[thin]
        d=torch.linalg.cross(current[k]-current[i],n)
        e=torch.linalg.cross(n,current[j]-current[i])
        rows.append(derivative(j,d)+derivative(k,e)-derivative(i,e+d))
        slack.append(previous[thin]-.68)
    if len(stretch):
        i,j=start[stretch],end[stretch]
        d=torch.nn.functional.normalize(current[j]-current[i],dim=1)/length[stretch,None]
        lower=(edge[stretch]<.81)
        d=torch.where(lower[:,None],d,-d)
        rows.append(derivative(j,d)-derivative(i,d))
        slack.append(torch.where(lower,original[stretch]-.81,1.26-original[stretch]))
    if len(far):
        vec=current[far]-base[far]
        rows.append(derivative(far,-torch.nn.functional.normalize(vec,dim=1)))
        slack.append(13.6-vec.norm(dim=1))
    return gpu(feasible(step.cpu().numpy(),torch.cat(rows).flatten(1).cpu().numpy(),torch.cat(slack).cpu().numpy(),80))


def bounds(v,f):
    edges=torch.cat((f[:,:2],f[:,1:],f[:,::2]))
    a,b,c=v[f].unbind(1)
    normal=torch.linalg.cross(b-a,c-a)
    metric=(v[edges[:,1]]-v[edges[:,0]]).norm(dim=1)
    def loss(q):
        tri=q[f]
        r,s,t=tri.unbind(1)
        n=torch.linalg.cross(s-r,t-r)
        area=(n*normal).sum(1)/normal.square().sum(1).clamp_min(1.e-12)
        length=(q[edges[:,1]]-q[edges[:,0]]).norm(dim=1)/metric
        penalty=((.82-length).relu().square()+(length-1.23).relu().square()).sum()
        penalty+=((.74-area).relu().square()+(area-1.58).relu().square()).sum()
        return penalty,area.min(),length.min(),length.max()
    return loss



def intermediate(src,v,times):
    """Sample the original GLB's joint motion and corrective tracks on a 128-step grid."""
    from refine_fit import Skin
    from refine_correct import schedule
    from refine_impact import at_times,transforms
    sk=Skin.load(src/"skin.npz")
    with np.load(src/"correction.npz") as pack:
        sh=gpu(pack["shape"])
    phase=np.asarray(times,int)
    if np.any((phase<0)|(phase>=len(sk.world)*128)):
        raise ValueError("Outside animation")
    field=transforms(gpu(at_times(sk,phase,128)),gpu(sk.ids,torch.long),gpu(sk.weights))
    w=gpu(schedule(len(sk.world),len(sh),128)[phase])
    xyz=gpu(v)+(w@sh.flatten(1)).reshape(-1,len(v),3)
    return ((field[...,:3]@xyz[...,None])[...,0]+field[...,3]).cpu().numpy()

def run(src,cache,dest,steps,rate,between=()):
    k=Kernels()
    evidence=Evidence.load(src,cache,k)
    with np.load(src/"standing.npz") as parts, np.load(src/"correction.npz") as data:
        tags=parts["roles"]
        v=data["base"]
        poses=data["points"]
    f=np.load(src/"surface.npz")["f"]
    move=np.isin(tags,FIXTURES)
    V,F=compact(v,f,move)
    edges=gpu(edge_faces(F),torch.int32)
    faces=gpu(F,torch.int32)
    h,side=basis(src.name,V,tags[move],bool(between))
    if between:
        poses=np.concatenate([poses,intermediate(src,v,between)])
    guard=Guard(k,v,poses,f,move,h,side)
    if between:
        guard.frames.update(range(len(poses)-len(between)+1,len(poses)+1))
        guard.test=guard.full[sorted(guard.frames)].contiguous()
    test=bounds(gpu(V),faces.long())
    h,side,base=gpu(h),gpu(side),gpu(V)
    p=torch.zeros((h.shape[1],3),device=h.device)
    def shape(p):return base+side*(h@p)
    def log(*args):print(src.name,*args,flush=True)
    optimizer=torch.optim.Adam([p],lr=rate)
    best=None
    history=[]
    for i in range(steps+1):
        coarse=min(1.,i/(.68*steps))
        tune=np.interp(i/steps,[0,.25,.49,.8,1],[0.,0.,1.35,2.1,3.8])
        g,score=evidence.measure(shape(p),faces,edges,limit=5.-3.8*coarse,fine=tune)
        mean,worst=float(score.mean()),float(score.min())
        if i==0:
            baseline=mean
            log("initial",mean,worst,len(h),p.shape)
        if best is None or mean>best[0]+1.e-6:
            hits=guard.check(p)
            if not len(hits):
                best=(mean,p.clone())
            elif best is None:raise ValueError("Invalid initial rigid pose")
            else:
                guard.frames.update(hits[:,0].tolist())
                guard.test=guard.full[sorted(guard.frames)].contiguous()
                guard.cache=None
                p.copy_(best[1])
                optimizer.state.clear()
                continue
        if i%20==0 or i==steps:
            log(i,round(mean,7),round(worst,6),round(best[0],7),round(float((shape(p)-base).norm(dim=1).max()),3),len(guard.frames),history[-1][2:] if history else [])
        if i==steps:break
        u=p.clone()
        optimizer.param_groups[0]["lr"]=rate*(.055+.945*(1-i/steps)**1.25)
        optimizer.zero_grad(set_to_none=True)
        p.requires_grad_()
        q=shape(p)
        reg,*_=test(q)
        smooth=.0009*p.square().sum()+.00068*(q-base).square().sum()+6.*reg
        loss=(q*g.detach()).sum()+smooth
        loss.backward()
        optimizer.step()
        p.requires_grad_(False)
        shift=clip_shape(base,shape(u),shape(p),h,side,faces.long(),p-u)
        step,attempts=guard.try_step(u,shift)
        if between and (not step.abs().max().item() or attempts>4):
            # A contact on one post should not freeze the wall and both shafts.
            # Accept a partial update only after testing the whole assembly.
            for code in ("Body","Frame","Rail","Upright"):
                active=h[gpu(tags[move]==code,torch.bool)].abs().amax(0)>0.
                if not active.any():continue
                piece=(p-u)*active[:,None]
                base_step=u+step
                piece=clip_shape(base,shape(base_step),shape(base_step+piece),h,side,faces.long(),piece)
                guard.cache=None
                step+=guard.try_step(base_step,piece)[0]
            guard.cache=None
        for trial in range(9):
            q=shape(u+step)
            _,area,mn,mx=test(q)
            if area>.61 and mn>.77 and mx<1.33 and (q-base).norm(dim=1).max()<18.:break
            step*=.65
        else:step.zero_()
        if trial:guard.cache=None
        if not step.abs().max().item():
            optimizer.state.clear()
            guard.cache=None
        p.copy_(u+step)
        history.append([mean,worst,attempts,float(step.abs().max())])
    if not best or best[0]<baseline+.00001:raise ValueError("No improvement")
    # Keep untouched coordinates at their original precision.
    diff=(side*(h@best[1])).cpu().numpy().astype(float)
    out=v.copy()
    out[move]+=diff
    model=trimesh.Trimesh(out,f,process=False)
    if not model.is_volume or model.area_faces.min()<1.e-6:raise ValueError("Damaged surface")
    dest.mkdir(parents=True,exist_ok=False)
    np.savez(dest/"fit.npz",vertex=np.flatnonzero(move),delta=diff,params=best[1].cpu().numpy(),reference=v[move],labels=tags[move])
    report=dict(name=src.name,reference_version=src.parent.name,source=sha(src/"walk.glb"),hash=sha(dest/"fit.npz"),evidence=sha(cache/"evidence.npz"),
                steps=steps,rate=rate,between=list(between),before=baseline,after=best[0],history=history)
    save(dest/"fit.json",report)
    log("best",best[0],"offset_px",np.max(np.abs(diff)))


def fitted_body(mesh,roles,ids,reference,delta):
    """Apply a single rigid rest-shape correction without resampling any adjacent object."""
    if (not np.array_equal(ids,np.flatnonzero(np.isin(roles,FIXTURES))) or not len(ids)
            or not np.array_equal(mesh.vertices[ids],reference) or delta.shape!=reference.shape
            or not np.isfinite(delta).all() or np.linalg.norm(delta,axis=1).max()>=18.):
        raise ValueError("Rigid rest coordinates or offsets changed")
    result=mesh.copy()
    result.vertices[ids]+=delta
    if not result.is_volume or result.area_faces.min()<1.e-6:
        raise ValueError("Invalid closed components")
    triangles=mesh.triangles
    actual=result.triangles
    a,b,c=np.moveaxis(triangles,1,0)
    d,e,f=np.moveaxis(actual,1,0)
    original=np.cross(b-a,c-a)
    ratio=np.sum(np.cross(e-d,f-d)*original,axis=1)/np.sum(original**2,axis=1)
    lengths=result.edges_unique_length/mesh.edges_unique_length
    if not (ratio.min()>.6 and lengths.min()>.76 and lengths.max()<1.34):
        raise ValueError("Excessive change in a rigid triangle")
    return result


def apply_fit(folder,body,rig,shape,points,tags,joint,k,scale):
    import json
    from refine_suite import verified
    rec=json.loads((folder/"fit.json").read_bytes())
    source=output_folder(rec.get("reference_version","coach_v627"),folder.name)
    if (rec["name"]!=source.name or not verified(source) or rec["source"]!=sha(source/"walk.glb")
            or rec["hash"]!=sha(folder/"fit.npz") or not rec["before"]<rec["after"]<=1.):
        raise ValueError("Recheck rigid fit and its input")
    with np.load(folder/"fit.npz") as fit:
        ids=fit["vertex"]
        diff=fit["delta"]
        if (not np.array_equal(tags[ids],fit["labels"]) or np.any(rig.ids[ids,0]!=joint)
                or np.any(rig.weights[ids,0]!=1.) or np.any(shape[:,ids])
                or np.max(np.abs(points[:,ids]-body.vertices[ids]))>.001):
            raise ValueError("Unexpected change to the frame or its attachment")
        result=fitted_body(body,tags,ids,fit["reference"],diff)
    # The export and the baseline contact test both use metres for the rest
    # pose. Also compare in pixel space, where near-coplanar triangles may
    # trigger the float32 test even on an unchanged, verified source.
    faces=gpu(result.faces,torch.int32)
    if len(detect(k,gpu(result.vertices*scale)[None].contiguous(),faces)):
        raise ValueError("Intersection in the fitted rest pose (metres)")
    hits=detect(k,gpu(result.vertices)[None].contiguous(),faces)
    if len(hits):
        old=detect(k,gpu(body.vertices)[None].contiguous(),faces)
        def pairs(x):return set(map(tuple,np.sort(x[:,1:].cpu().numpy(),axis=1)))
        if pairs(hits)-pairs(old) or np.isin(result.faces[hits[:,1:].cpu().numpy()],ids).any():
            raise ValueError("New intersection in the fitted rest pose (pixels)")
    actual=points.copy()
    actual[:,ids]+=diff
    info={key:rec[key] for key in ("source","hash","evidence","before","after")}
    info.update(vertices=len(ids),offset_px=float(np.linalg.norm(diff,axis=1).max()),version=folder.parent.name)
    return result,actual,info


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("version")
    parser.add_argument("cache")
    parser.add_argument("output")
    parser.add_argument("names",nargs="+")
    parser.add_argument("--steps",type=int,default=180)
    parser.add_argument("--rate",type=float,default=.36)
    parser.add_argument("--between",type=int,nargs="+",default=[],help="Additional times in 1/128 phase units")
    args=parser.parse_args()
    if args.steps<=0 or not 0.<args.rate<=1.:parser.error("Invalid solve parameters")
    light()
    for name in args.names:
        run(output_folder(args.version,name),output_folder(args.cache,name),output_folder(args.output,name),args.steps,args.rate,args.between)
        torch.cuda.empty_cache()