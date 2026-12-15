"""Estimate the two banks of the animated galley in registered sprite pixel coordinates."""
import numpy as np


def observe(seq,lib,angle):
    """Sample both rows at full pixel scale with up to two missed views."""
    from night_hull import ORDER
    if seq.unit.name!="trireme" or seq.period!=30 or seq.orbit.canvas_size!=750:
        raise ValueError("Uncalibrated rowing sheet")
    o=seq.orbit
    cams=np.array([np.column_stack((o.basis(i,angle)[:2],np.array(o.anchor)+.5)) for i in ORDER],np.float32)
    result=[]
    for phase in range(seq.period):
        field=np.zeros((77,465,465),np.uint8)
        lib.carve(seq.masks(phase)[ORDER],cams,len(ORDER),o.canvas_size,465,77,1.,-14.,2,field)
        field[47:]=0
        field[:,:,232-77:232+78]=0
        v=np.argwhere(field)[:,::-1].astype(float)-[232,232,14]
        result.append([spine(v,phase,side) for side in (-1,1)])
    return np.array(result)


def anchors():
    # Nominal displacement along the hull at a neutral stroke. Values are refined
    # independently from the 32 input silhouettes.
    return np.array([-132,-86,-40,5,51,97,142,190, -116,-71,-19,25,63,112,161],float)


def spine(cloud,phase,side):
    base=anchors()
    long=np.arange(len(base))<8
    forward=np.interp(phase,[0,8,15,22,30],[0,1,0,-1,0])
    lift=np.clip(1.-abs(phase-15)/7.,0.,1.)
    drift=-.014*np.sin(phase*np.pi/15.)
    ref=np.where(long,109.,90.)
    intercept=np.c_[base+(ref-62)*(.31*forward)+.43,
                    np.where(long,12.+11*lift,4.+7.*lift)+base*drift]
    slope=np.c_[np.full(15,.31*forward),np.where(long,-.44+.24*lift,-.31+.25*lift)+drift*forward]
    x,y,z=cloud.T
    valid=(x*side>=78)&(x*side<=193)&(z<33)&(abs(y)<232)
    points=cloud[valid]*[side,1.,1.]
    result=[]
    for j in range(len(base)):
        a,b=intercept[j],slope[j]
        offsets=points[:,0]-ref[j]
        ok=(np.abs(offsets)<(11 if long[j] else 8))
        xx=offsets[ok]
        X=points[ok,1:]
        for tol in (5.,3.45,3.,2.8):
            diff=X-(a+b*xx[:,None])
            distance=(diff**2).sum(1)
            w=np.clip(1-distance/(tol**2),0.,1.)
            if (w>0).sum()<14:break
            design=np.column_stack([np.ones(len(xx)),xx])
            prior=np.diag([8.,740.])
            a,b=np.linalg.solve((design.T*w)@design+prior,(design.T*w)@X+prior@np.vstack([intercept[j],slope[j]]))
        residual=points[:,1:]-(a+b*offsets[:,None])
        ids=(np.abs(residual[:,0])<8)&(np.abs(residual[:,1])<5.4)
        counts=np.bincount(points[ids,0].astype(int),minlength=200)
        lo=115 if long[j] else 93
        occupied=np.flatnonzero((counts>=3)&(np.arange(200)>=lo))
        if not len(occupied):raise ValueError((phase,side,j,a,b,'no blade'))
        tip=occupied[np.flatnonzero(np.diff(np.r_[occupied,500])>2)[0]]
        result.append([*a,*b,tip])
    return np.array(result)


def normalized(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-10)


def motion(mesh,skin):
    """Robust rigid component of the original motion in world coordinates."""
    xyz=skin.points(mesh.vertices)
    v=mesh.vertices
    part=((np.abs(v[:,0])<64)|(v[:,2]>52))&(v[:,2]<240)
    out=[]
    for p in xyz:
        ids=part.copy()
        for _ in range(4):
            a,b=v[ids].mean(0),p[ids].mean(0)
            l,e,h=np.linalg.svd((p[ids]-b).T@(v[ids]-a))
            r=l@h
            t=b-r@a
            diff=np.linalg.norm(v@r.T+t-p,axis=1)
            ids &= diff<np.percentile(diff[ids],82)
        out.append(np.column_stack((r,t)))
    return np.array(out)


def targets(track,hull,radius,slope,clearance=2.):
    """Axis, emergence and a seat on the hull for every visible oar."""
    side=np.tile([-1.,1.],(len(track),1)).repeat(15,axis=1)
    ref=np.tile(np.repeat([109.,90.],[8,7]),2)
    a,b,u,w,tip=track.reshape(len(track),30,5).transpose(2,0,1)
    unit=np.stack((side,u,w),axis=-1)
    axis=normalized(unit)
    plane=np.zeros_like(axis)
    plane[:,:,0]=side
    plane[:,:,2]=-slope
    normal=plane@hull[:,:,:3].transpose(0,2,1)
    right=radius+clearance+(normal*hull[:,None,:,3]).sum(2)
    start=np.stack((ref*side,a,b),axis=-1)
    x0=ref+(right-(normal*start).sum(2))/(normal*unit).sum(2)
    length=(tip+.5-x0)*np.linalg.norm(unit,axis=2)
    origin=start+(x0-ref)[...,None]*unit
    width=normalized(np.stack((-u*side,np.ones_like(u),np.zeros_like(u)),axis=-1))
    depth=np.cross(axis,width)
    basis=np.stack((axis,width,depth),axis=-1)
    return origin,basis,length


def template(n=10):
    t=np.array([0.,.04,.16,.28,.36,.45,.54,.63,.74,.84,.91,.96,.99,1.])
    # Cross-sections in the dry part and rounded ends of the blade.
    width=np.array([1.62,2.1,2.08,2.1,2.42,3.8,5.25,6.3,6.9,6.55,5.6,4.2,2.65,1.25])
    height=np.array([1.68,2.1,2.1,2.13,2.26,2.7,3.1,3.4,3.52,3.3,2.7,2.,1.5,.9])
    fixed=np.array([1.62,2.1,2.08,2.1,2.13,2.17,2.24,2.35,2.75,3.80,4.36,4.5,4.,2.85])
    edge=np.array([1.68,2.1,2.1,2.13,2.15,2.1,2.09,2.04,2.,1.96,1.84,1.61,1.11,.7])
    angle=2*np.pi*np.arange(n)/n
    y,z=np.cos(angle),np.sin(angle)
    basis=np.column_stack([np.repeat(t,n),np.outer(fixed,y).ravel(),np.outer(edge,z).ravel(),
                           np.outer(width-fixed,y).ravel(),np.outer(height-edge,z).ravel()])
    faces=[]
    for ring in range(len(t)-1):
        for j in range(n):
            a,b=ring*n+j,ring*n+(j+1)%n
            faces.extend([[a,b,b+n],[a,b+n,a+n]])
    for offset in range(1,n-1):
        k=(len(t)-1)*n
        faces.extend([[0,offset+1,offset],[k,k+offset,k+offset+1]])
    return basis,np.array(faces)


def geometry(track,hull,radius,slope,clearance=2.):
    origin,rotation,length=targets(track,hull,radius,slope,clearance)
    if np.min(length)<12.:raise ValueError("Invalid visible sweep")
    # The far end crosses the waterline. Interpolate the visible volume between
    # a partially submerged section and the full paddle at the top of the stroke.
    lo,hi=np.percentile(length,[16,98],axis=0)
    dry=np.clip((length-lo)/np.maximum(hi-lo,1.e-6),0.,1.)[:,:,None].repeat(2,axis=2)
    return origin,rotation,length,dry


def sail_weights(vertices):
    """Bilinear controls in the long and vertical directions of the sail."""
    y=np.array([-117.,-76.,-49.,-23.,-2.,35.,88.])
    z=np.array([57.,83.,113.,144.,176.,207.,236.,270.,314.])
    def interval(x,p):
        i=(np.searchsorted(p,x,side="right")-1).clip(0,len(p)-2)
        return i,((x-p[i])/(p[i+1]-p[i])).clip(0,1)
    i,u=interval(vertices[:,1],y)
    j,w=interval(vertices[:,2],z)
    table=np.zeros((len(z),len(y)),int)
    table[1:,1:-1]=np.arange(1,(len(z)-1)*(len(y)-2)+1).reshape(len(z)-1,-1)
    pivots=np.array([[0.,b,a] for a in z[1:] for b in y[1:-1]])
    ids=np.column_stack([table[j,i],table[j,i+1],table[j+1,i],table[j+1,i+1]])
    weights=np.column_stack([(1-u)*(1-w),u*(1-w),(1-u)*w,u*w])
    return pivots,ids,weights


def assemble(body,hull,bind,poses,sample,field=None,ports=None):
    import trimesh
    from refine_fit import Skin
    _,faces=template()
    base,orient,length,dry=poses
    if not (len(base)==len(hull) and 0<=bind<len(hull)):raise ValueError("Invalid stroke")
    local=sample[None,:,:3]*np.column_stack((length[bind],np.ones((30,2))))[:,None,:]
    local[:,:,1:]+=dry[bind,:,None,:]*sample[None,:,3:]
    if ports is not None:
        local[:,:10,0]=-ports[bind,:,None]
    points=base[bind,:,None]+local@orient[bind].transpose(0,2,1)
    n=len(body.vertices)
    r,tr=hull[:,:,:3],hull[:,:,3]
    rest=np.array(body.vertices)
    if field is not None:
        shift,wind=field
        pivots,joint,blend=sail_weights(rest)
        steps=np.vstack((np.zeros((1,3)),wind[bind]))
        rest+=shift+(steps[joint]*blend[:,:,None]).sum(1)
    vertices=np.vstack((rest@r[bind].T+tr[bind],points.reshape(-1,3)))
    triangles=np.vstack((body.faces,(n+np.arange(30)[:,None,None]*len(sample)+faces[None]).reshape(-1,3)))
    ship=trimesh.Trimesh(vertices,triangles,process=False)
    if not ship.is_volume or not ship.is_winding_consistent:raise ValueError("Invalid rowing mesh")
    # Ordinary linear-blend controls, up to four influences at each vertex.
    # The axial driver controls the visible span. Paired edge controls taper the
    # exposed portion as the blade crosses the free surface.
    names=["Hull"]
    parents=[-1]
    ids=np.zeros((len(vertices),4),int)
    weights=np.zeros_like(ids,float)
    weights[:n,0]=1.
    joints=[tr[bind]]
    tips=[tr[bind]+r[bind,:,2]*32.]
    rots=[r@r[bind].T]
    paths=[tr]
    if field is not None:
        ids[:n]=joint
        weights[:n]=blend
        for b,pivot in enumerate(pivots):
            names.append(f"Sail.{b+1:02}")
            parents.append(0)
            path=(r@(pivot+wind[:,b])[:,:,None])[:,:,0]+tr
            joints.append(path[bind])
            tips.append(path[bind]+r[bind,:,2]*5.)
            rots.append(rots[0])
            paths.append(path)
    speed=sample[:,0]*.58
    gain=sample[:,3:]*[.045,.067]
    for j in range(30):
        first=len(names)
        key="Oar."+("L" if j<15 else "R")+f".{j%15+1:02}"
        names.extend([key]+[key+"."+suffix for suffix in ("Span","Wide","Narrow","Upper","Lower")])
        parents.extend([0]+[first]*5)
        sl=slice(n+j*len(sample),n+(j+1)*len(sample))
        ids[sl]=first+np.column_stack([np.zeros((len(sample),2),int),2+(gain[:,0]<0),4+(gain[:,1]<0)])
        ids[sl,1]+=1
        weights[sl,1]=speed
        weights[sl,2:]=np.abs(gain)
        weights[sl,0]=1.-weights[sl,1:].sum(1)
        if np.any(weights[sl]<0):raise ValueError("Overlapping span controls")
        rel=orient[:,j]@orient[bind,j].T
        axis=orient[:,j,:,0]
        u=(length[:,j]-length[bind,j])/.58
        w=dry[:,j]-dry[bind,j]
        corrections=[np.zeros_like(axis),axis*u[:,None]]
        for k,rate in [(1,.045),(2,.067)]:
            control=orient[:,j,:,k]*(w[:,k-1]/rate)[:,None]
            corrections.extend([control,-control])
        for i,correction in enumerate(corrections):
            offset=orient[bind,j]@np.array([[0,0,0],[.85,0,0],[.66,.04,0],[.66,-.04,0],
                                           [.70,0,.03],[.70,0,-.03]])[i]*length[bind,j]
            joint=base[bind,j]+offset
            joints.append(joint)
            tips.append(joint+axis[bind]*(12. if not i else 3.))
            rots.append(rel)
            paths.append(base[:,j]+rel@offset+correction)
        if ports is not None:
            # One extension to the actual side. The length of this segment is
            # independent of the variation in visible length at the waterline.
            names.append(key+".Seat")
            parents.append(first)
            ring=slice(sl.start,sl.start+10)
            ids[ring,0]=len(names)-1
            weights[ring]=[1.,0.,0.,0.]
            path=base[:,j]-axis*ports[:,j,None]
            joints.append(path[bind])
            tips.append(path[bind]+axis[bind]*1.3)
            rots.append(rel)
            paths.append(path)
    for i in range(1,4):
        for j in range(i):
            same=ids[:,j]==ids[:,i]
            weights[same,j]+=weights[same,i]
            weights[same,i]=0.
    ids[weights==0.]=0
    if len(names)>256:raise ValueError("Too many joints for the byte index exporter")
    rig=Skin(names,parents,np.array(joints),np.array(tips),ids,weights,np.stack(rots,1),np.stack(paths,1))
    return ship,rig