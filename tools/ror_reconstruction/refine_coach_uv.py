"""Interpolate original seam UVs on clipped faces and unwrap new edges and poles separately."""
import numpy as np
from refine_tail_glb import vacant


def tube(f,count,sides=12):
    rows=(count-2)//sides
    if count!=rows*sides+2:raise ValueError("Check number of rings")
    arc=np.r_[np.tile(np.arange(sides)/sides,rows),0.,0.]
    position=np.r_[np.repeat(np.arange(1,rows+1)/(rows+1),sides),0.,1.]
    x=arc[f]
    cap=f>=count-2
    x+=((np.ptp(x,axis=1)>.5)[:,None]&(x<.5))
    for j,k in zip(*np.where(cap)):
        ids=np.roll(f[j],-k)[1:]
        values=arc[ids]
        if np.ptp(values)>.5:values[values<.5]+=1.
        x[j,(k+1)%3]=values[0]
        x[j,(k+2)%3]=values[1]
        x[j,k]=values.mean()
    if x.min()<0. or x.max()>1.:raise ValueError("Seam")
    return np.stack((x,position[f]),2)


def extension(panel,v,f,faces,uv):
    source=f[panel.source]
    tex=uv[faces[panel.source]]
    result=[]
    for row,t,tri in zip(source,tex,panel.shell,strict=True):
        chart={int(j):p for j,p in zip(row,t)}
        value=[]
        for i in tri:
            if i<len(v):value.append(chart[i])
            else:
                a,b,u=panel.mix[i-len(v)]
                value.append(chart[int(a)]*(1-u)+chart[int(b)]*u)
        result.append(value)
    return np.array(result)


def rims(panel):
    # Continuous local coordinates per quad along the aperture perimeter.
    out=np.empty((*panel.reveal.shape,2))
    small=large=0
    for i,j in panel.strips:
        f=panel.reveal[i:j]
        # The two diagonal vertices of a quad are shared. Recover the
        # duplicated corners independently of the face winding.
        u,v,w=f[0]
        a,b,c=f[1]
        if u!=a:f=f[:,::-1]
        if len(f)==2:
            col=large%2*104+4
            row=large//2*14+4
            length=94.
            large+=1
        else:
            col=small%12*17+4
            row=small//12*10+34
            length=12.
            small+=1
        mapping={}
        for k in range(0,len(f),2):
            a,b,d=f[k]
            _,_,c=f[k+1]
            lower=length*k/len(f)+col
            upper=length*(k+2)/len(f)+col
            mapping.update({a:(lower,row),b:(upper,row),c:(lower,row+7),d:(upper,row+7)})
        out[i:j]=np.asarray([[mapping[id_] for id_ in tri] for tri in panel.reveal[i:j]])
    if small>72 or large>4 or np.ptp(out.reshape(-1,2),axis=0).max()>209:raise ValueError("Unexpected strip count")
    return out


def chart(mesh,panel,parts,v,f,original,weld,uv,size):
    if not np.array_equal(weld[original],f):raise ValueError("Changed source faces")
    height=234 if len(parts)>2 else 190
    x,y=vacant(uv,original,size,216,height)
    charts=[uv[original]] if panel is None else [uv[original[panel.keep]],extension(panel,v,f,original,uv),(rims(panel)+[x,y])/(size-1)]
    for j,part in enumerate(parts):
        pole=tube(part.faces,len(part.vertices))[:,:,[1,0]]
        if j<2:tile=pole*[200,36]+[x+5,y+98+48*j]
        else:tile=pole*[90,32]+[x+5+(j-2)*106,y+196]
        charts.append(tile/(size-1))
    u=np.concatenate(charts)
    values=np.column_stack([mesh.faces.ravel(),u.reshape(-1,2).astype(np.float32)])
    labels,indices=np.unique(values,axis=0,return_inverse=True)
    split=labels[:,0].astype(int)
    tri=indices.reshape(-1,3)
    if not np.array_equal(split[tri],mesh.faces) or len(np.unique(split))!=len(mesh.vertices):
        raise ValueError("Missing surface vertices")
    return split,tri,labels[:,1:],(x,y,216,height)