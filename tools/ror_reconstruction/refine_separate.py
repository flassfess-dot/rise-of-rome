"""Separate briefly touching triangles using the existing, shared spline controls."""
import numpy as np
import torch

from refine_correct import schedule
from refine_impact import at_times,penetration


def constrained(m,sk,sh,hits,maximum,eps=.001,iterations=14,radius=16):
    """Project the spline offsets onto linearized contact, stretch and area constraints."""
    from scipy.optimize import minimize
    if not 0<eps<=.02 or not 1<=radius<=192 or not 0<maximum<=1. or not len(hits):
        raise ValueError("Invalid contact window or limit")
    period=len(sk.world)
    n=len(sh)
    core=np.unique(m.faces[hits[:,1:]])
    rows=np.flatnonzero(np.isin(m.faces,core).any(1))
    ids=np.unique(m.faces[rows])
    rows=np.searchsorted(ids,m.faces[rows])
    center=np.searchsorted(ids,core)
    F=torch.as_tensor(rows)
    E=torch.as_tensor(np.unique(np.sort(np.concatenate([rows[:,[0,1]],rows[:,[0,2]],rows[:,[1,2]]]),axis=1),axis=0))
    times=np.unique((hits[:,0,None]+np.arange(-radius,radius+1))%(1024*period))
    base=np.arange(0,period*1024,64)
    t=np.union1d(times,base)
    check=np.searchsorted(t,base)
    target=np.searchsorted(t,times)
    pairs=np.unique(np.sort(hits[:,1:],axis=1),axis=0)
    P=torch.as_tensor(np.searchsorted(ids,m.faces[pairs]))
    weights=schedule(period,n,1024)[t]
    ctrl=np.flatnonzero(weights[target].max(0)>.0005)
    field=at_times(sk,t,1024)
    A=(field[:,sk.ids[ids]]*sk.weights[ids][None,:,:,None,None]).sum(2)
    B=(A[...,:3]@m.vertices[ids][...,None])[...,0]+A[...,3]
    b=torch.as_tensor(B)
    Z=torch.as_tensor(sh[:,ids]).double()
    H=torch.as_tensor(A[...,:3])
    v=torch.as_tensor(m.vertices[ids])
    W=torch.as_tensor(weights)
    a,c,d=F.T
    i,j=E.T
    def normal(X):return torch.linalg.cross(X[:,c]-X[:,a],X[:,d]-X[:,a])
    ref=torch.cat([b[check],v[None].expand(n,-1,-1)])
    normal0=normal(ref)
    area=normal0.square().sum(2).clamp_min(1.e-14)
    length=(ref[:,i]-ref[:,j]).norm(dim=2).clamp_min(.000001)
    grid=ctrl[:,None],center[None,:]
    u=torch.zeros(len(ctrl),len(core),3,dtype=torch.float64,requires_grad=True)
    count=u.numel()
    if not 0<count<=600:raise ValueError("Local contact region too large")
    caps=Z[grid].norm(dim=2).clamp_min(maximum)
    def evaluate(u):
        z=Z.clone()
        z[grid]=z[grid]+u
        D=(W@z.flatten(1)).reshape(-1,len(ids),3)
        x=b+(H@D[...,None])[...,0]
        X=torch.cat([x[check],v[None]+z])
        ratio=(normal(X)*normal0).sum(2)/area
        edge=(X[:,i]-X[:,j]).norm(dim=2)/length
        gap=penetration(x[target],P)
        return gap,ratio,(edge-1.).abs(),caps-z[grid].norm(dim=2)
    _,r,e,_=evaluate(u)
    rmin=(r.detach()-(.002 if radius>16 else .00005)).clamp_max(.434)
    emax=(e.detach()+.00001).clamp_min(.297)
    attempt=None
    for it in range(iterations+1):
        gap,ratio,strain,cap=evaluate(u)
        tests=[(gap.amin(0),eps),(ratio-rmin,0.),(emax-strain,0.),(cap,-.0000003)]
        if gap.detach().min()>=eps*.35 and ratio.detach().min()>=.43003 and strain.detach().max()<=.29999 and cap.detach().min()>=-1.e-6:
            attempt=u.detach().numpy().copy()
            if gap.detach().min()>=eps*.97:break
        if it==iterations:break
        gradients=[]
        defects=[]
        for vals,lower in tests:
            vals=vals.flatten()
            order=torch.argsort(vals.detach())
            cutoff=.00005 if lower==eps else 0.
            for row in order[:24]:
                q=vals[row]
                v0=float(q.detach())
                if v0>lower+cutoff:break
                grad=torch.autograd.grad(q,u,retain_graph=True)[0].numpy().ravel()
                L=np.linalg.norm(grad)
                if L<1.e-10:continue
                gradients.append(grad/L)
                defects.append((lower-v0)/L)
        if not gradients:break
        G=np.array(gradients)
        rhs=np.array(defects)
        action=minimize(lambda y: .5*y@y,np.zeros(count),jac=lambda y:y,
              constraints=dict(type="ineq",fun=lambda y:G@y-rhs,jac=lambda y:G),
              method="SLSQP",options=dict(maxiter=40,ftol=1.e-13))
        if not action.success:
            reg=G@G.T+np.eye(len(rhs))*1.e-5
            sol=minimize(lambda y:(.5*y@(reg@y)-y@rhs,reg@y-rhs),np.zeros(len(rhs)),jac=True,
                         bounds=[(0,None)]*len(rhs),method="L-BFGS-B",options=dict(ftol=1.e-17,gtol=1.e-11))
            step=sol.x@G
        else:step=action.x
        if not np.all(np.isfinite(step)):raise ValueError("Nonfinite step")
        with torch.no_grad():u.add_(torch.as_tensor(step.reshape(u.shape))*min(1.,.12/max(np.linalg.norm(step),1.e-10)))
    out=sh.copy()
    if attempt is None:raise ValueError("No feasible local separation")
    out[ctrl[:,None],core[None,:]]+=attempt
    return out