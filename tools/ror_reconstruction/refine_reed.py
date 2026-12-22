"""Fit one rigid basket to the complete set of 32 x 45 movement images."""
from refine_cart_views import gpu,project
from refine_contours import distance_images,edge_faces
from refine_guard_correct import triangle_ratios
from refine_contact import detect
from refine_silhouette_fit import metric,bound,length
from scipy.spatial import cKDTree
import torch
import numpy as np


class Carried:
    def __init__(self,k,p):
        self.k=k
        self.x=gpu(p["v"])
        self.n=len(self.x)
        self.faces=gpu(p["f"],torch.int32)
        self.edges=gpu(edge_faces(p["f"]),torch.int32)
        self.rot=gpu(p["R"])
        self.centre=gpu(p["C"])
        self.anchor=gpu(p["anchor"])
        self.camera=gpu(p["cam"])
        target=p["target"]
        self.size=target.shape[-1]
        self.truth=gpu(target,torch.bool)
        self.blocked=gpu(p["body"],torch.bool)
        self.hit=gpu(p["hit"])
        self.union=gpu(p["union"])
        self.baseline=gpu(p["score"])
        self.sdf=torch.empty_like(self.truth,dtype=torch.float32)
        for t,frame in enumerate(target):
            distance_images(k,frame.astype(np.uint8)*255,self.sdf[t])
        self.near=gpu(contacts(p["points"],p["ii"]))
        self.d2=torch.cdist(self.x,self.x).square()

    def blur(self,w):
        def fn(q):return w@q
        return fn

    def kernel(self,radius):
        w=torch.exp(self.d2*(-.5/radius**2))
        return self.blur(w/w.sum(1,keepdim=True))

    def pose(self,v):
        return ((v-self.anchor)@self.rot.transpose(1,2)+self.centre[:,None]).contiguous()

    def forces(self,v,fine,priority=None):
        xyz=self.pose(v)
        uv,z=project(self.k,xyz,self.faces,self.camera,self.size)
        fresh=(z!=0)&~self.blocked
        score=(self.hit+(self.truth&fresh).sum((2,3)))/(self.union+(~self.truth&fresh).sum((2,3)))
        z.masked_fill_(self.blocked,0x45800000)
        grad=torch.zeros_like(xyz)
        args=(uv,self.edges,self.camera,z,self.sdf,grad,self.n,len(self.edges),self.size,2.5,float(fine))
        if priority is None:
            self.k.call("contour",len(self.edges),32,len(xyz),*args)
        else:
            self.k.call("contour_priority",len(self.edges),32,len(xyz),*args,priority.contiguous())
        return (grad@self.rot).mean(0)/32.,score

    def measure(self,v):
        x=v[None]
        r,e=triangle_ratios(self.x[None],x,self.faces.long(),self.edges[:,:2].long())
        return [float(r.min()),float(e.min()),float(e.max()),int(len(detect(self.k,x,self.faces)))]


def contacts(pts,ids):
    far=np.full(len(ids),np.inf)
    for x in pts:
        dist=cKDTree(np.delete(x,ids,axis=0)).query(x[ids],distance_upper_bound=12.)[0]
        np.minimum(far,dist,out=far)
    return far


@torch.no_grad()
def optimize(model,steps=220):
    x=model.x
    cap=2.8*((model.near-1.6)/4.3).clamp(0,1)*((68.-x[:,2])/6.).clamp(0,1)
    live=(cap>0).int()
    ref=x[None].contiguous()
    v=x.clone()
    wide,mid,small=[model.kernel(s) for s in (4.,2.,1.15)]
    base=model.baseline
    p=None
    for i in range(steps+1):
        frac=i/steps
        fine=min(4.,.25+3.75*(1.-(1.-frac)**1.55))
        g,s=model.forces(v,fine,p)
        if i%50==0 or i==steps:
            print(i,round(float(s.mean()),7),round(float(s.min()),6),int((s<.99).sum()),int((s<base-.0001).sum()),round(float((s-base).min()),6),round(float(length(v-x).max()),4),np.round(model.measure(v),3),flush=True)
        if i==steps:break
        p=1.+((base+.0003-s)*8500).clamp(0.,18.)*min(1.,frac*2)
        blur=wide if frac<.18 else mid if frac<.5 else small
        g=blur(g)
        step=.072*(1-frac)**1.65+.00065
        v-=g/length(g).clamp_min(.0025)*step
        delta=v-x
        delta+=((.087*(1.-frac)**2)+.003)*(small(delta)-delta)
        v=x+bound(delta,cap[:,None])
        for _ in range(3):
            v+=metric(model,x,ref,v[None],live,True)[0]
            v=x+bound(v-x,cap[:,None])
    return v,s


@torch.no_grad()
def tune(model,seed,steps=230):
    x=model.x
    cap=3.1*((model.near-1.22)/3.2).clamp(0,1)*((74.-x[:,2])/6.).clamp(0,1)
    live=(cap>0).int()
    ref=x[None].contiguous()
    v=seed.clone()
    small=model.kernel(.90)
    base=model.baseline
    p=None
    best=None
    for i in range(steps+1):
        frac=i/steps
        fine=2.+2.*(1.-(1.-frac)**1.85)
        g,s=model.forces(v,fine,p)
        if i%5==0 or i==steps:
            worse=(s<base-.00007).sum()
            value=s.mean()-.003*(.99012-s).relu().sum()-.00034*worse-.09*(base-s-.00005).relu().sum()
            if best is None or value>best[0]:
                r,e,l,c=model.measure(v)
                if r>.43 and e>.70 and l<1.30 and not c:best=(value,v.clone(),s.clone(),i)
        if i%100==0 or i==steps:
            print(i,round(float(s.mean()),7),round(float(s.min()),6),int((s<.99).sum()),int(worse),round(float((s-base).min()),6),np.round(model.measure(v),3),flush=True)
        if i==steps:break
        wanted=1.+((base+.00015-s)*161000).clamp(0.,175.)+((.9904-s)*5100).clamp(0.,25.)
        p=wanted if p is None else .86*p+.14*wanted
        g=g*(.40+.60*frac)+small(g)*(.60-.60*frac)
        step=.024*(1-frac)**1.65+.00022
        v-=g/length(g).clamp_min(.0025)*step
        delta=v-seed
        delta+=.066*(1.-frac)**2*(small(delta)-delta)
        v=x+bound(seed+bound(delta,.87)-x,cap[:,None])
        for _ in range(3):
            v+=metric(model,x,ref,v[None],live,True)[0]
            v=x+bound(v-x,cap[:,None])
    _,v,s,i=best
    print("best",i,round(float(s.mean()),7),round(float(s.min()),6),int((s<.99).sum()),int((s<base-.00006).sum()),round(float((s-base).min()),6),np.round(model.measure(v),3),flush=True)
    return v,s


def refresh(model,p,seq,points):
    size=seq.orbit.canvas_size
    cams=p["cam"].copy()
    cams[:,:2,3]+=p["origin"]
    body=gpu(np.delete(p["full"],p["ff"],axis=0),torch.int32)
    count=model.size
    r=torch.arange(count,device="cuda")
    i=torch.arange(32,device="cuda")[:,None,None]
    x=gpu(p["origin"][:,0],torch.long)[:,None,None]+r[None,None,:]
    y=gpu(p["origin"][:,1],torch.long)[:,None,None]+r[None,:,None]
    for t in range(0,len(points),5):
        _,buf=project(model.k,gpu(points[t:t+5]),body,gpu(cams),size)
        visible=buf!=0
        reference=np.array([[np.array(seq.frame(d,j).getchannel("A")) for d in range(32)] for j in range(t,t+5)])
        truth=gpu(reference>127,torch.bool)
        model.hit[t:t+5]=(visible&truth).sum((2,3))
        model.union[t:t+5]=(visible|truth).sum((2,3))
        model.blocked[t:t+5]=visible[:,i,y,x]


@torch.no_grad()
def glide(model,v,threshold=.99011):
    tiny=np.random.default_rng(21)
    ds=tiny.normal(size=(288,3))
    ds*=tiny.uniform(.012,.10,size=(len(ds),1))/np.linalg.norm(ds,axis=1)[:,None]
    shifts=gpu(np.vstack((np.zeros((1,3)),ds)))
    xyz=model.pose(v)
    score=model.forces(v,2.4)[1]
    result=torch.zeros((len(score),3),device=v.device)
    for t in torch.where(score.amin(1)<threshold)[0].tolist():
        parts=[]
        for delta in shifts.split(24):
            _,z=project(model.k,(xyz[t][None]+delta[:,None]).contiguous(),model.faces,model.camera,model.size)
            fresh=(z!=0)&~model.blocked[t]
            parts.append((model.hit[t]+(model.truth[t]&fresh).sum((2,3)))/(model.union[t]+(~model.truth[t]&fresh).sum((2,3))))
        all_scores=torch.cat(parts,0)
        err=(threshold-all_scores).relu()
        risk=torch.maximum(model.baseline[t]+.00011,score[t].clamp(max=threshold))-all_scores
        cost=err.sum(1)+err.amax(1)+.00085*length(shifts).flatten()+.26*(score[t]-all_scores).relu().sum(1)
        cost[1:]+=(risk[1:]>.00008).any(1)*1.
        j=int(cost.argmin())
        result[t]=shifts[j]
        score[t]=all_scores[j]
    return result.cpu().numpy(),score.cpu().numpy()

def grip(k,m,p,ii,ff):
    # A hand can be closer in the bind pose than in any animation key.
    # Roll back geometry only on the offending handle faces and nearby rings.
    f=gpu(m.faces,torch.int32)
    original=gpu(p["base"])
    v=gpu(m.vertices)
    def hits(x):
        h=detect(k,x[None],f).cpu().numpy()[:,1:]
        known=np.isin(h,ff)
        return h[known.any(1)]
    if len(hits(original)):raise ValueError("Check original grip")
    h=hits(v)
    if not len(h):return m
    bad=np.intersect1d(ii,np.unique(m.faces[h]))
    if len(bad)>30:raise ValueError("Check grip position")
    seed=v.clone()
    near=np.unique(m.faces[np.isin(m.faces,bad).any(1)])
    wide=np.unique(m.faces[np.isin(m.faces,near).any(1)])
    blend=torch.zeros_like(v[:,:1])
    wider=np.unique(m.faces[np.isin(m.faces,wide).any(1)])
    outer=np.unique(m.faces[np.isin(m.faces,wider).any(1)])
    blend[outer]=.12
    blend[wider]=.30
    blend[wide]=.54
    blend[near]=.82
    blend[bad]=1.
    for i in range(1,11):
        test=seed+(original-seed)*blend*min(1.,i*.1)
        if len(hits(test)):continue
        output=m.copy()
        output.vertices[outer]=(seed+(original-seed)*blend*min(1.,(i+.45)*.1))[outer].cpu().numpy()
        a,b=triangle_ratios(original[None],gpu(output.vertices[None]),f.long(),gpu(edge_faces(m.faces)[:,:2],torch.long))
        print("Grip",len(bad),i,float(a.min()),float(b.min()),float(b.max()),flush=True)
        if a.min()<.43 or b.min()<.70 or b.max()>1.30 or len(hits(gpu(output.vertices))):continue
        return output
    raise ValueError("Unresolved bind contact")