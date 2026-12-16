"""Reopen the gap aft of the sail, extend the mast, and splice both animated lifts."""
import argparse
from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree
import trimesh

from night_worker import save,sha
from refine_action_bundle import checked
from refine_cart_views import Kernels,light,gpu
from refine_correct import schedule
from refine_fit import Skin
from refine_impact import sweep,at_times
from refine_pitch_fit import evaluate
from refine_rigging_sources import NAME
from refine_silhouette_basis import FixedHull,separating_margin
from refine_source import output_folder
from refine_subframe import affine
from rig_gltf import read_mesh


ANCHORS=((7930,7991),(7950,7988))
FOOT=9715


def check_sockets(f):
    # The cuts refer to this topology, including the winding at each mouth.
    ids=[*ANCHORS[0],*ANCHORS[1],FOOT]
    ref=np.array([[10345,10343,10340],[10303,10327,10324],[10338,10344,10334],
                  [10265,10329,10262],[7584,7245,7318]])
    if len(f)<=max(ids) or not np.array_equal(f[ids],ref):raise ValueError("Check rigging sockets")


def unit(v):
    return v/np.linalg.norm(v,axis=-1,keepdims=True).clip(1.e-10)


def circle(c,axis,r,count=9):
    u=unit(axis)
    ref=np.zeros_like(u)
    ref[:,1]=1.
    v=unit(np.cross(u,ref))
    w=np.cross(v,u)
    phi=np.arange(count)*2.*np.pi/count
    return c[:,None]+r*(np.cos(phi)[None,:,None]*w[:,None]+np.sin(phi)[None,:,None]*v[:,None])


def bridge(a,b):
    if len(a)==len(b):
        return [v for i in range(len(a)) for v in ([a[i-1],a[i],b[i]],[a[i-1],b[i],b[i-1]])]
    if len(b)==3:return [t[::-1] for t in bridge(b,a)]
    if len(a)!=3 or len(b)%3:raise ValueError('Invalid tube collar')
    links=[]
    skip=len(b)//3
    for j in range(3):
        i=skip*j
        links.append([a[j-1],a[j],b[i-1]])
        for t in range(1,skip):
            links.append([a[j-1],b[i-t],b[i-t-1]])
        links.append([a[j],b[i],b[i-1]])
    return links


def joint(p,idx):
    tri=p[:,idx]
    edge=tri-tri[:,[0]]
    center=tri.mean(1)
    n=unit(np.cross(edge[:,1],edge[:,2]))
    throat=center[:,None]+.26*(tri-center[:,None])
    return center,n,throat


def rope(nodes,faces,starts,segment,side,radius,clear):
    a,d=starts
    A,B=faces[a],faces[d,::-1]
    ca,na,ra=joint(nodes,A)
    cb,nb,rb=joint(nodes,B)
    # B is reversed so nb already points into the yard.
    x0=ca+na*1.95
    x1=cb-nb*1.55
    def at(x):
        t=(x*side-segment[:,0,0])/(segment[:,1,0]-segment[:,0,0])
        return segment[:,0]+t[:,None]*(segment[:,1]-segment[:,0])
    body=[at(x) for x in (14.,25.,57.,92.,115.,125.,134.,139.,144.)]
    for i,w in enumerate((.1,.38,.72,1.)):
        body[5+i][:,2]+=w*clear
    control=[x0,*body,x1]
    # Use an intermediate ring at either socket to keep the bend smooth.
    rings=[ra]
    for i,c in enumerate(control):
        last=len(control)-1
        if not i:axis=unit(.77*na+.23*unit(control[1]-c))
        elif i==last:axis=unit(.76*nb+.24*unit(c-control[-2]))
        else:axis=unit(unit(c-control[i-1])+unit(control[i+1]-c))
        rd=.72*radius if i in (0,last) else radius
        if side==1 and i>=last-1:rd*=.73
        rings.append(circle(c,axis,rd))
    rings.append(rb)
    ix=[A]
    index=nodes.shape[1]
    for v in rings:
        ix.append(index+np.arange(v.shape[1]))
        index+=v.shape[1]
    ix.append(B)
    for r,j in ((0,1),(-1,-2)):
        tangent=rings[r][0]-rings[r][0].mean(0)
        sample=rings[j][0]-rings[j][0].mean(0)
        score=np.array([np.sum(unit(tangent)*unit(np.roll(sample,n,axis=0)[::3])) for n in range(9)])
        for k in ([0,1] if not r else [-1,-2]):ix[k]=np.roll(ix[k],-int(round(int(np.argmax(score))/3)))
    cells=np.vstack([np.asarray(bridge(i,j)) for i,j in zip(ix[:-1],ix[1:])])
    return np.concatenate(rings,1),cells,ix


def put_ropes(v,f,lines,radius):
    additions=[];triangles=[];cut=[];charts=[]
    offset=0
    for i,side in enumerate((-1,1)):
        patch,cells,ix=rope(v,f,ANCHORS[i],lines[:,i],side,radius,[1.2,2.45][i])
        cut.extend(ANCHORS[i])
        cells[cells>=v.shape[1]]+=offset
        charts.append([np.where(a>=v.shape[1],a+offset,a) for a in ix])
        additions.append(patch)
        triangles.append(cells)
        offset+=patch.shape[1]
    return np.concatenate(additions,axis=1),np.vstack(triangles),np.array(cut),charts


def band(v,f):
    x,y,z=v.T
    mast=(z>260.)&(abs(x+2.)<13.)&(y>-6.)&(y<13.)
    top=mast[f].any(1)
    i,j=f[top],np.roll(f[top],-1,axis=1)
    u=~mast[i]&~mast[j]
    edge=dict(zip(i[u],j[u]))
    ring=[next(iter(edge))]
    while len(ring)<len(edge):ring.append(edge[ring[-1]])
    if edge[ring[-1]]!=ring[0] or len(set(ring))!=len(ring) or len(ring)!=u.sum():
        raise ValueError('Mast boundary must be a single loop')
    return mast,top,np.array(ring)


def bell(s):
    t=np.clip(s,0.,1.)
    return t*t*(3.-2.*t)


def drape(v,frame,mast,alpha=1.,low=108.,span=26.):
    x,y,z=v.T
    extent=116.
    radial=bell((extent-abs(x))/57.)
    depth=np.maximum(0.,frame[:,1]+22.)
    upper=np.where(y>-6.,bell((265.-z)/5.),bell((263.-z)/7.))
    yard=1.-bell((abs(x)-51.)/11.)*bell((z-252.)/6.)
    dy=alpha*depth*bell((z-low)/span)*radial*upper*yard*bell((76.-abs(y))/25.)
    dy[mast]=0.
    return np.column_stack([np.zeros(len(x)),-dy,np.zeros(len(x))])


def spar(local,f,alpha,v,foot=FOOT):
    # Duplicate the upper loop. The original loop closes the old bulge on the canvas.
    m,top,r=band(v,f)
    if len(r)!=12:raise ValueError('Mismatched mast section')
    delta=np.stack([drape(v,fr,m,alpha) for fr in local])
    moved=local+delta
    start=local.shape[1]
    add=[local[:,r],moved[:,r].mean(1,keepdims=True)]
    faces=f.copy()
    mapping=np.arange(start)
    mapping[r]=start+np.arange(len(r))
    faces[top]=mapping[faces[top]]
    A=f[foot]
    center,n,throat=joint(moved,A)
    add.append(throat)
    d=np.array([0.,0.,1.])
    c=local[:,r].mean(1)
    phi=np.arctan2(v[r,1]-4.,v[r,0]+2.)
    a=np.mean(np.unwrap(phi)-np.arange(12)*np.pi/6)
    angle=a+np.arange(12)*np.pi/6.
    disk=np.stack([np.cos(angle),np.sin(angle),np.zeros(12)],axis=1)
    for z,rad in [(126,7.),(132,6.1),(145,6.4),(160,6.3),(177,6.15),(195,6.),(210,5.9),(230,5.8),(242,5.7)]:
        u=(z-120.)/130.
        axis=c*u+(1.-u)*np.array([-.8,4.,120.])
        axis[:,2]=z+(c[:,2]-v[r,2].mean())*u
        if z==126:
            axis=center+4.5*n-.2*d+[0.,2.8,0.]
            # Tilt the first ring to follow the socket, then taper into vertical.
            normal=unit(n+.1*d)
            right=unit(np.cross(np.array([0.,1.,0.]),normal))
            aft=np.cross(normal,right)
            add.append(axis[:,None]+rad*(right[:,None]*disk[None,:,0,None]+aft[:,None]*disk[None,:,1,None]))
            continue
        add.append(axis[:,None]+disk*rad)
    ids=[np.arange(start+sum(s.shape[1] for s in add[:j]),start+sum(s.shape[1] for s in add[:j+1])) for j in range(len(add))]
    # keep wood grain upright on the 12-sided extension
    attach=np.sum(unit((throat[0]-center[0]))[None]*np.stack([np.roll(disk,h,axis=0)[::4] for h in range(12)]),axis=(1,2))
    seq=[A,ids[2]]+[np.roll(j,int(np.argmax(attach))) for j in ids[3:]+[ids[0]]]
    cells=np.vstack([np.column_stack([r,np.roll(r,-1),np.full(len(r),ids[1][0])]),*[bridge(i,j) for i,j in zip(seq,seq[1:])]])
    pts=np.concatenate([moved,*add],axis=1)
    return pts,faces,cells,delta,seq,top,r


def motion(original,sk,target,delta):
    # Use the actual sail skin for the new vertices. Keep all existing skeleton
    # channels. Solve the fixed corrective basis in joint-local coordinates.
    base=target[-1]
    count=len(original["base"])
    n=len(base)
    if not np.allclose(original["weights"],schedule(30,24)):raise ValueError("Check phase basis")
    active=np.any(delta!=0.,axis=(0,2))
    match=np.flatnonzero((original["base"][:,2]>100)&(sk.ids[:,0]!=0))
    pick=match[cKDTree(original["base"][match]).query(base[count:])[1]]
    parent=np.r_[np.arange(count),pick]
    skin=replace(sk,ids=sk.ids[parent],weights=sk.weights[parent])
    A=affine(skin,1)
    ids=np.r_[np.flatnonzero(active),np.arange(count,n)]
    field=A.cpu().numpy()[:,ids].astype(float)
    rest=np.linalg.solve(field[...,:3],(target[:-1,ids]-field[...,3])[...,None])[...,0]
    weights=original["weights"]
    solution=np.linalg.lstsq(weights,(rest-base[ids]).reshape(30,-1),rcond=None)[0]
    shape=np.zeros((len(weights[0]),n,3),np.float32)
    shape[:,:count]=original["shape"]
    shape[:,ids]=solution.reshape(len(weights[0]),-1,3)
    points=evaluate(A,gpu(base),gpu(weights),gpu(shape)).cpu().numpy()
    maximum=float(np.linalg.norm(points-target[:-1],axis=2).max())
    if not np.isfinite(maximum) or maximum>.5:raise ValueError(f"Check corrective error {maximum}")
    return dict(base=base,shape=shape,weights=weights,points=points,scale=original["scale"]),skin,maximum


def charts(loops,tri,base,rect):
    # One longitudinal seam per cylinder. Ring spacing follows the 3D arclength.
    uv=np.full((len(base),2),np.nan)
    path=np.stack([base[a].mean(0) for a in loops])
    distance=np.r_[0.,np.linalg.norm(np.diff(path,axis=0),axis=1).cumsum()]
    distance=np.maximum.accumulate(distance+np.arange(len(distance))*.5)
    for group,z in zip(loops,distance/distance[-1]):
        uv[group,0]=np.arange(len(group))/len(group)
        uv[group,1]=z
    corners=uv[tri]
    u=corners[:,:,0]
    u+=((np.ptp(u,axis=1)>.5)[:,None]&(u<.5))
    if not np.isfinite(corners).all() or corners.min()<0. or corners.max()>1.:
        raise ValueError("Cannot unwrap cylindrical seam")
    return corners*rect[2:]+rect[:2]


def surface(uv,tri,base,faces,keep,part,cells,mast,ropes):
    # Leave texel centres and distances unchanged on the 1024px parent atlas.
    # A larger canvas gives each new surface a private UV island.
    src=uv[tri[keep]].astype(float)*1023.
    a=np.arange(12)*np.pi/6.
    rim=np.column_stack([np.cos(a),np.sin(a)])*12.
    cap=np.stack([rim,np.roll(rim,-1,axis=0),np.zeros_like(rim)],1)+[1080.,320.]
    section=charts(mast,part[12:],base,[1048,24,64,256])
    cords=[charts(seq,link,base,[1140+55*i,24,24,284]) for i,(seq,link) in
           enumerate(zip(ropes,np.split(cells,2),strict=True))]
    corners=np.concatenate([src,cap,section,*cords])/1279.
    stream=np.column_stack([faces.ravel(),corners.reshape(-1,2).astype(np.float32)])
    vertices,idx=np.unique(stream,axis=0,return_inverse=True)
    split=vertices[:,0].astype(int)
    remap=idx.reshape(-1,3)
    if not np.array_equal(split[remap],faces):raise ValueError("Check seam")
    u,v,w=corners[len(src):].transpose(1,0,2)
    a,b=v-u,w-u
    if np.min(abs(a[:,0]*b[:,1]-a[:,1]*b[:,0]))<=1.e-10:raise ValueError("UV fold")
    return dict(split=split,tri=remap,uv=vertices[:,1:].astype(np.float32))


def balance(pack,skin,mesh,cord_start,walk_hash):
    """Correct small contour errors on the two oblique views of the foot."""
    import torch
    from refine_contours import Silhouettes
    from refine_guard_correct import triangle_ratios
    from refine_source import ASSETS,discover,PixelCentre

    item=discover(ASSETS)[NAME]
    if sha(item.sheet)!=walk_hash:raise ValueError("Changed source animation")
    model=Silhouettes(PixelCentre(item),30,mesh,views=(18,30))
    start=pack["points"]
    chosen=(start[0,:,2]>86.)&(abs(start[0,:,1])<75.)&(skin.ids[:,0]!=0)
    # Freeze the folded corners of the sail just above the deck.
    chosen[(abs(start[0,:,0])<102.)&(start[0,:,2]<103.)]=False
    chosen[cord_start:]=False
    ids=np.flatnonzero(chosen)
    basis=pack["weights"]
    smooth=basis@np.linalg.pinv(basis)
    current=start.copy()
    for radius in (.085,.085,.085,.085,.085,.035):
        grad,_=model.forces(gpu(current),limit=1.6,fine=4.)
        step=grad[:,ids]
        offset=radius*(step/step.norm(dim=2,keepdim=True).clamp_min(.02)).cpu().numpy()
        update=(smooth@offset.reshape(len(basis),-1)).reshape(offset.shape)
        current[:,ids]-=.8*update+.1*(np.roll(update,1,axis=0)+np.roll(update,-1,axis=0))
    field=affine(skin,1)
    mat=field.cpu().numpy()[:,ids,:,:3].astype(float)
    raw=np.linalg.solve(mat,(current[:,ids]-start[:,ids])[...,None])[...,0]
    adjust=np.linalg.lstsq(basis,raw.reshape(len(basis),-1),rcond=None)[0]
    pack["shape"][:,ids]+=adjust.reshape(-1,len(ids),3)
    after=evaluate(field,gpu(pack["base"]),gpu(basis),gpu(pack["shape"]))
    ratio,length=triangle_ratios(gpu(start),after,model.faces.long(),model.edges[:,:2].long())
    pack["points"]=after.cpu().numpy()
    shift=float(np.linalg.norm(pack["points"]-start,axis=2).max())
    stats=dict(max_offset=shift,area=float(ratio.min()),short=float(length.min()),long=float(length.max()))
    if (shift>.6 or stats["area"]<.43 or stats["short"]<.70 or stats["long"]>1.3 or
            not torch.isfinite(after).all()):raise ValueError(f"Too much deformation {stats}")
    return stats


def rebuild(parent,records,lines):
    source=checked(parent,"result.json")
    rig=output_folder(source["rig"],NAME)
    sk=Skin.load(rig/"skin.npz")
    with np.load(parent/"correction.npz") as packet:original=dict(packet)
    q=original["points"]
    xyz=original["base"]
    f=np.load(rig/"surface.npz")["f"]
    check_sockets(f)
    verts,_,tri,uv,image=read_mesh(parent/"walk.glb")
    dist,weld=cKDTree(xyz).query(verts/float(original["scale"]))
    if (image.shape!=(1024,1024,3) or dist.max()>.0004 or len(xyz)!=15288 or
            not np.array_equal(f,weld[tri]) or lines.shape!=(2,30,2,2,3)):
        raise ValueError("Check trireme parent and socket indices")
    hull=np.load(rig/"rowing.npz")["hull"].astype(float)
    frames=(q-hull[:,None,:,3])@hull[:,:,:3]
    local=np.concatenate([frames,xyz[None]],axis=0)
    b,faces,part,delta,mast,top,_=spar(local,f,.665,frames.mean(0))
    mod=b[:-1]@hull[:,:,:3].transpose(0,2,1)+hull[:,None,:,3]
    count=len(xyz)
    mod[:,:count]=q+delta[:-1]@hull[:,:,:3].transpose(0,2,1)
    target=np.concatenate([mod,b[[-1]]],axis=0)
    # The unanimated yard sits slightly above its closest walking pose.
    # Bind this line with more clearance. Keep the two actions independent.
    bind=lines[0,21].copy()
    bind[1,1,2]+=2.
    axes=np.concatenate([lines[0],bind[None]],axis=0)
    radius=round(records["width"]*.494,2)
    add,cells,cut,ropes=put_ropes(target,faces,axes,radius)
    target=np.concatenate([target,add],axis=1)
    pack,skin,gap=motion(original,sk,target,delta)
    keep=np.delete(np.arange(len(f)),np.r_[cut,FOOT])
    whole=np.vstack([faces[keep],part,cells])
    base=pack["base"]
    mesh=trimesh.Trimesh(base,whole,process=False)
    if (not mesh.is_volume or not mesh.is_winding_consistent or mesh.area_faces.min()<1.e-7 or
            len(mesh.split(only_watertight=False))!=31):
        raise ValueError("Check watertight ship and 30 oars")
    chart=surface(uv,tri,base,whole,keep,part,cells,mast,ropes)
    region=(np.abs(base[:,1])<80.)&(base[:,2]>111.)
    chart.update(f=whole,region=region)
    # In addition to manifold checks, guard against inverted old faces.
    stable=f[(~top)&np.any(np.any(delta!=0,axis=(0,2))[f],axis=1)]
    def normal(pts):
        i,j,k=stable.T
        return np.cross(pts[:,j]-pts[:,i],pts[:,k]-pts[:,i])
    na,nb=normal(np.concatenate([q,xyz[None]])),normal(np.concatenate([pack["points"],base[None]]))
    ratio=float(np.min((na*nb).sum(2)/(na*na).sum(2)))
    if not ratio>.05:raise ValueError(f"Check preserved face orientation {ratio}")
    if not np.array_equal(pack["shape"][:,:count][:,~np.any(delta!=0,axis=(0,2))],
                          original["shape"][:,~np.any(delta!=0,axis=(0,2))]):
        raise ValueError("Changed original animation outside canvas")
    proof=dict(radius=radius,max_error=gap,min_dot_ratio=ratio,vertices=len(base),faces=len(whole))
    proof["balance"]=balance(pack,skin,mesh,len(base)-add.shape[1],records["walk"])
    return pack,skin,mesh,chart,proof


def gaps(v,tri,sk,shape,hits):
    # Evaluate both faces at the reported fraction of a phase, plus the eight
    # neighbouring 1/1024 samples in each direction including the loop boundary.
    weights=schedule(len(sk.world),len(shape),1024)
    for start in range(0,len(hits),20):
        row=hits[start:start+20]
        times=(8*row[:,0,None]+np.arange(-8,9))%(len(sk.world)*1024)
        ids=np.repeat(tri[row[:,1:]].reshape(-1,6),17,axis=0)
        t=times.ravel()
        mat=at_times(sk,t,1024).astype(float)
        field=(mat[np.arange(len(t))[:,None,None],sk.ids[ids]]*sk.weights[ids][...,None,None]).sum(2)
        points=v[ids]+np.einsum("nk,knvc->nvc",weights[t],shape[:,ids])
        p=(field[...,:3]@points[...,None])[...,0]+field[...,3]
        yield separating_margin(p[:,:3],p[:,3:]).reshape(-1,17)


def verify(k,mesh,sk,shape):
    import torch
    from refine_contact import detect
    v=mesh.vertices
    f=mesh.faces
    fixed=FixedHull(mesh,sk,np.any(shape!=0.,axis=(0,2)))
    rest=detect(k,gpu(v[None].copy()),gpu(f,torch.int32)).cpu().numpy()
    if len(rest):
        margin=separating_margin(v[f[rest[:,1]]],v[f[rest[:,2]]])
        if not (margin>0).all():
            raise ValueError(f"Rest contact {margin.min()} {f[rest[margin.argmin(),1:]]}")
    hits=sweep(k,mesh,sk,shape,128)
    keep,report=fixed.check(hits)
    actual=hits[keep]
    print("contact checks",len(hits),report,len(actual),flush=True)
    minimum=None
    if len(actual):
        margin=np.vstack(list(gaps(v,f,sk,shape,actual)))
        minimum=float(margin.min())
        if not (margin>0).all():
            bad=actual[margin.min(1)<=0]
            raise ValueError(f"Contact {minimum} {len(bad)} {f[bad[:3,1:]]}")
    return dict(samples=len(sk.world)*128,hull=report,narrow=len(actual)*17,margin=minimum)


def run(version,source,dest):
    rec=checked(source,"record.json")
    parent=output_folder(version,NAME)
    pack,skin,mesh,chart,stats=rebuild(parent,rec,np.load(source/"lifts.npy"))
    print(stats,flush=True)
    proof=verify(Kernels(),mesh,skin,pack["shape"])
    dest.mkdir(exist_ok=False,parents=True)
    skin.save(dest/"skin.npz")
    np.savez(dest/"correction.npz",**pack)
    np.savez(dest/"surface.npz",**chart)
    save(dest/"build.json",dict(stats=stats,proof=proof,parent=version,source=sha(parent/"result.json"),
        registration=sha(source/"record.json"),rgb=rec["rgb"],
        files={f.name:sha(f) for f in dest.glob("*.npz")}))
    print(proof,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("parent")
    parser.add_argument("records")
    parser.add_argument("dest")
    args=parser.parse_args()
    light()
    run(args.parent,output_folder(args.records,NAME),output_folder(args.dest,NAME))