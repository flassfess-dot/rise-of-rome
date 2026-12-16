"""Measure a narrow sprite trace near a moving figure, using the existing registered views."""
import argparse

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares

from night_worker import save,sha,throttle
from refine_source import discover,ASSETS,PixelCentre,output_folder
from refine_suite import verified
from refine_thin import edge_samples


def extreme(v,tags):
    driver=v[tags=='Driver']
    a,b=driver[driver[:,0].argmin()],driver[driver[:,0].argmax()]
    return np.array([a,b])


def alignment(seq,p,endpoints):
    """Refine the projected stroke using uncovered pixels, then include nearby negative evidence."""
    o=seq.orbit
    cams=np.array([o.basis(d,30)[:2] for d in range(32)])
    masks=seq.masks(p)>127
    endpoint=endpoints.astype(float)
    for delta in [7.,3.,1.85]:
        rows=[]
        for d,frame in enumerate(masks):
            a,b=endpoint@cams[d].T+o.anchor
            axis=b-a
            length=np.linalg.norm(axis)
            if length<30:continue
            axis/=length
            wide=ndi.binary_opening(frame,structure=np.ones((3,3)))
            y,x=np.where(frame&~ndi.maximum_filter(wide,size=5))
            uv=np.c_[x,y]-a
            t=uv@axis/length
            n=np.array([axis[1],-axis[0]])
            w=uv@n
            use=(abs(w)<delta)&(t>.025)&(t<.975)
            k=t[use,None]
            norm=n@cams[d]
            rows.append(np.column_stack([(1.-k)*norm,k*norm,w[use]]))
        if len(rows)<8 or sum(map(len,rows))<100:raise ValueError("Insufficient line samples")
        samples=np.vstack(rows)
        A,z=samples[:,:6],samples[:,6]
        def fun(q):return np.r_[A@q-z,q*.35]
        sol=least_squares(fun,np.zeros(6),loss="soft_l1",f_scale=.26)
        endpoint+=sol.x.reshape(2,3)
    pts=edge_samples(seq,p,endpoint)
    M,dist,tgt=pts[:,:6],pts[:,6],pts[:,7]
    s=tgt*2.-1
    def fun(q):return np.r_[np.maximum(0,(np.abs(dist-M@q[:6])-q[6])*s+.07),q[:6]*.42,(q[6]-.5)*1.5]
    sol=least_squares(fun,np.r_[np.zeros(6),.5],loss="soft_l1",f_scale=.1,max_nfev=22)
    result=endpoint+sol.x[:6].reshape((2,3))
    valid=np.abs(dist-M@sol.x[:6])<sol.x[6]
    return result,sol.x[6],int(tgt.sum()),int(tgt[valid].sum()),int((1-tgt)[valid].sum())


def sample_colour(seq,lines):
    o=seq.orbit
    cams=np.array([o.basis(d,30)[:2] for d in range(32)])
    colors=[]
    for p in range(0,len(lines),3):
        ray=lines[p,:6].reshape(2,3)
        for k in range(32):
            frame=np.asarray(seq.frame(k,p))
            m=frame[:,:,3]>127
            thin=m&~ndi.maximum_filter(ndi.binary_opening(m,structure=np.ones((3,3))),size=5)
            y,x=np.where(thin)
            a,b=ray@cams[k].T+o.anchor
            d=b-a
            L=np.linalg.norm(d)
            if L<50:continue
            axis=d/L
            t=(np.c_[x,y]-a)@axis/L
            gap=np.abs((np.c_[x,y]-a)@np.array([axis[1],-axis[0]]))
            use=(gap<lines[p,6])&(t>.1)&(t<.95)
            colors.append(np.column_stack([t[use],frame[y[use],x[use],:3]]))
    c=np.vstack(colors)
    use=c[(c[:,0]>=.12)&(c[:,0]<=.95),1:]
    if len(use)<1000:raise ValueError("Insufficient colour samples")
    return np.median(use,axis=0).round().astype(int).tolist(),len(use)


def measure(src,dest):
    if src.name!="chariot_archer" or not verified(src):raise ValueError("Check the registered figure")
    seq=PixelCentre(discover(ASSETS)[src.name])
    if dest.exists() or seq.period!=45:raise ValueError("Check output and walk period")
    with np.load(src/"standing.npz") as parts,np.load(src/"correction.npz") as raw:
        tags,pts=parts["roles"],raw["points"]
    lines=[]
    for p,v in enumerate(pts):
        line,r,n,a,b=alignment(seq,p,extreme(v,tags))
        if not (.45<r<.95 and a>300 and a>3*b):
            raise ValueError(f"Unreliable trace in phase {p}")
        lines.append(np.r_[line.ravel(),r,n,a,b])
    lines=np.asarray(lines)
    radius=round(float(lines[:,6].mean()),2)
    colour,samples=sample_colour(seq,lines)
    dest.mkdir(parents=True)
    np.savez(dest/"trace.npz",lines=lines)
    record=dict(source=sha(src/"walk.glb"),version=src.parent.name,period=seq.period,views=32,
                hash=sha(dest/"trace.npz"),colour=colour,samples=samples,radius=radius)
    save(dest/"trace.json",record)
    print(record,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("version")
    parser.add_argument("output")
    args=parser.parse_args()
    throttle(1)
    name="chariot_archer"
    measure(output_folder(args.version,name),output_folder(args.output,name))