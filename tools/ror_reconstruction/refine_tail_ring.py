"""Excise the flattened end of a welded horse tail and stitch an articulated brush to it."""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

# Local [across, down the lock, towards the cart]. Units are sprite pixels.
ORIGIN=np.array([0.,-15.,112.])
B=np.array([[1.,0.,0.],[0.,.65,-np.sqrt(1-.65**2)],[0.,np.sqrt(1-.65**2),.65]])


def loop(f,sel):
    """The directed cut-edge ring, in the winding of the new surface."""
    m=sel[f].sum(1)
    steps={}
    for face in f[(m==1)|(m==2)]:
        edges=list(zip(face,np.roll(face,-1)))
        a,b=next((a,b) for a,b in edges if sel[a] and not sel[b])
        d,c=next((a,b) for a,b in edges if not sel[a] and sel[b])
        if (a,b) in steps:raise ValueError("Non-manifold section")
        steps[a,b]=(c,d)
    if not steps:raise ValueError("Missing section")
    e=min(steps)
    res=[]
    while e in steps:
        res.append(e)
        e=steps.pop(e)
    if e!=res[0] or steps:raise ValueError("Expected one closed section")
    return np.array(res)


@dataclass
class Ring:
    old:np.ndarray
    cut:np.ndarray
    weight:np.ndarray
    fraction:np.ndarray
    keep:np.ndarray

    def section(self,points):
        i,j=self.cut.T
        return points[...,i,:]*(1.-self.weight)+points[...,j,:]*self.weight

    def lookup(self):
        return {tuple(edge):len(self.old)+k for k,edge in enumerate(self.cut)}


def trim(v,f,role,s=25.25):
    a=(v-ORIGIN)@B.T
    valid=(role=="Horse")&(a[:,1]>s)&(a[:,2]>-18.)
    g=f[valid[f].all(1)]
    graph=csr_matrix((np.ones(g.size),(g.ravel(),np.roll(g,1,1).ravel())),shape=(len(v),len(v)))
    tag=connected_components(graph,directed=False)[1]
    tip=np.argmin(np.linalg.norm(v-[-2.8,2.4,71.2],axis=1))
    drop=tag==tag[tip]
    if drop.sum()<100 or not valid[drop].all():raise ValueError("Unrecognised tail")
    i,j=loop(f,drop).T
    u=(s-a[i,1:2])/(a[j,1:2]-a[i,1:2])
    if not (.01<u.min()<=u.max()<.99):raise ValueError("Cut grazes a vertex")
    path=a[i]*(1-u)+a[j]*u
    start=np.argmin(path[:,2]+.15*abs(path[:,0]))
    index=np.roll(np.arange(len(i)),-start)
    length=np.linalg.norm(path-np.roll(path,-1,0),axis=-1)[index]
    if length.min()<.035:raise ValueError("Hairline edge at cut")
    frac=np.r_[0.,length.cumsum()[:-1]]/length.sum()
    return Ring(np.flatnonzero(~drop),np.column_stack([i,j])[index],u[index],frac,~drop)


def collar(f,ring):
    """Clip welded triangles and retain barycentric maps to their original UV islands."""
    keep=ring.keep
    count=keep[f].sum(1)
    whole=np.flatnonzero(count==3)
    idx=np.cumsum(keep)-1
    lookup=ring.lookup()
    added=[]
    recipe=[]
    for i in np.flatnonzero((count>0)&(count<3)):
        poly=[]
        for h,a in enumerate(f[i]):
            j=(h+1)%3
            b=f[i,j]
            if keep[a]:poly.append((idx[a],h,h))
            if keep[a]!=keep[b]:
                edge=(b,a) if keep[a] else (a,b)
                poly.append((lookup[edge],j if keep[a] else h,h if keep[a] else j))
        for k in range(1,len(poly)-1):
            tri=[poly[0],poly[k],poly[k+1]]
            added.append([item[0] for item in tri])
            recipe.append([(i,left,right) for _,left,right in tri])
    return np.vstack([idx[f[whole]],added]),whole,np.array(recipe)


def stitch(fraction,n,rows):
    """Zipper the uneven section to a regular set of longitudinal strands."""
    arc=np.r_[fraction,1.]
    m=len(fraction)
    i=j=0
    out=[]
    while i<m or j<n:
        a=i%m
        b=m+j%n
        if j==n or (i<m and arc[i]+arc[i+1]<(2*j+1)/n):
            out.append((a,(i+1)%m,b))
            i+=1
        else:
            out.append((a,m+(j+1)%n,b))
            j+=1
    for row in range(rows):
        for i in range(n):
            a=m+row*n+i
            b=m+row*n+(i+1)%n
            if row+1==rows:out.append((a,b,m+rows*n))
            else:out.extend([(a,b,b+n),(a,b+n,a+n)])
    return np.array(out)