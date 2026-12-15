"""Join compatible animated surfaces at the waist of a carrying worker."""
from dataclasses import replace
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
import trimesh

from refine_seal import boundary
from refine_fit import Skin


def cut(mesh,skin,z,upper):
    if not mesh.is_volume or not np.isfinite(z):raise ValueError("Invalid input mesh or cut plane")
    below=(mesh.vertices[mesh.faces,2]<z).sum(1)>=2
    # Only the region containing the feet belongs to the lower body. The object
    # held by the hands can have a second, disconnected section below this plane.
    if not below.any() or below.all():raise ValueError("Plane misses the body")
    faces=mesh.faces[below]
    edges=np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    graph=sparse.csr_matrix((np.ones(len(edges)),edges.T),shape=(len(mesh.vertices),)*2)
    _,labels=connected_components(graph,directed=False)
    feet=labels[np.argmin(mesh.vertices[:,2])]
    below[below]=labels[faces[:,0]]==feet
    keep=mesh.faces[~below if upper else below]
    ids,inv=np.unique(keep.reshape(-1),return_inverse=True)
    f=inv.reshape(-1,3)
    v=mesh.vertices[ids]
    border=boundary(f)
    if not border:raise ValueError("No simple waist loop")
    loop=border[0]
    if len(loop)<16 or np.linalg.norm(v[loop,:2].mean(0))>18.:raise ValueError("Off-center seam")
    joints={0}
    for j in np.unique(skin.ids[ids][skin.weights[ids]>0]):
        while j not in joints:
            joints.add(j)
            j=skin.parents[j]
    joints=sorted(joints)
    remap=np.zeros(len(skin.names),int)
    remap[joints]=np.arange(len(joints))
    names=[skin.names[j] for j in joints]
    parents=[-1]+[int(remap[skin.parents[j]]) for j in joints[1:]]
    part=Skin(names,parents,skin.joints[joints],skin.tips[joints],remap[skin.ids[ids]],
              skin.weights[ids],skin.world[:,joints],skin.pos[:,joints])
    return v,f,part,loop


def merge(top,low):
    if len(top.names)+len(low.names)>256:raise ValueError("Rig would exceed 256 bones")
    if len(top.world)!=len(low.world):raise ValueError("Different clip lengths")
    # Keep one leg chain for each side. Any upper-surface control influenced
    # by a source hip remains attached to its original moving frame.
    names=[("Surface.Upper."+name.removeprefix("Surface.") if name in low.names[1:] else name) for name in top.names]
    offset=len(top.names)
    names+=["Surface.LowerOrigin"]+low.names[1:]
    if len(set(names))!=len(names):raise ValueError("Ambiguous joint names")
    parents=top.parents+[0]+[offset+j for j in low.parents[1:]]
    return Skin(names,parents,np.vstack([top.joints,low.joints]),np.vstack([top.tips,low.tips]),
        np.vstack([top.ids,low.ids+offset]),np.vstack([top.weights,low.weights]),
        np.concatenate([top.world,low.world],axis=1),np.concatenate([top.pos,low.pos],axis=1))


def seam(a,b,poses):
    """Minimum-cost closed triangulation, preferring short edges stable over time."""
    metric=np.zeros((len(a),len(b)))
    worst=metric.copy()
    for x in poses:
        lengths=cdist(x[a],x[b],"sqeuclidean")
        metric+=lengths/len(poses)
        np.maximum(worst,lengths,out=worst)
    metric+=.4*worst
    i,j=np.unravel_index(metric.argmin(),metric.shape)
    a=np.roll(a,-i)
    b=np.roll(b,-j)
    metric=np.roll(metric,(-i,-j),axis=(0,1))
    # Limit folded triangles by measuring orientation against the local radial vector.
    def cost(u,v,w):
        p,q,r=poses[0,u],poses[0,v],poses[0,w]
        normal=np.cross(q-p,r-p)
        radius=(p+q+r)/3
        radius[:,:,2]=0
        dot=(normal*radius).sum(2)
        norm=np.linalg.norm(normal,axis=2)
        cosine=dot/np.maximum(np.linalg.norm(radius,axis=2)*norm,1.e-6)
        return 2./np.maximum(norm,.01)+80*np.maximum(.3-cosine,0.)
    n,m=metric.shape
    a,b=np.r_[a,a[0]],np.r_[b,b[0]]
    ax,bx=a[:,None],b[None,:]
    upper=cost(ax,np.roll(ax,1,0),bx)
    lower=cost(ax,np.roll(bx,1,1),bx)
    table=np.full((n+1,m+1),np.inf)
    previous=np.zeros((n+1,m+1),bool)
    table[0,0]=0.
    for i in range(n+1):
        for j in range(m+1):
            if not (i or j):continue
            u=table[i-1,j]+upper[i,j] if i else np.inf
            l=table[i,j-1]+lower[i,j] if j else np.inf
            previous[i,j]=u<=l
            table[i,j]=metric[i%n,j%m]+min(u,l)
    faces=[]
    i,j=n,m
    while i or j:
        if previous[i,j]:
            faces.append([a[i],a[i-1],b[j]])
            i-=1
        else:
            faces.append([a[i],b[j-1],b[j]])
            j-=1
    return np.array(faces)


def relax(v,skin,faces,rings,steps):
    """Redistribute spacing and blend controls over just the two boundary rings."""
    from refine_fair import blend_weights
    edges=np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    A=sparse.csr_matrix((np.ones(len(edges)),edges.T),shape=(len(v),)*2)
    A=A[rings]
    A=sparse.diags(1./np.asarray(A.sum(1)).reshape(-1))@A
    dense=np.zeros((len(v),len(skin.names)))
    np.add.at(dense,(np.arange(len(v))[:,None],skin.ids),skin.weights)
    v=v.copy()
    for _ in range(steps):
        v[rings]=.45*v[rings]+.55*(A@v)
        dense[rings]=.4*dense[rings]+.6*(A@dense)
    ids,weights=blend_weights(dense[rings])
    skin=replace(skin,weights=skin.weights.copy(),ids=skin.ids.copy())
    skin.ids[rings]=ids
    skin.weights[rings]=weights
    return v,skin


def splice(top,bottom,z1=66.,z2=60.,smooth=4):
    if z1-z2<2.:raise ValueError("Waist rings too close")
    upper,fu,s1,a=cut(*top,z1,True)
    lower,fl,s2,b=cut(*bottom,z2,False)
    skin=merge(s1,s2)
    v=np.vstack([upper,lower])
    b=b[::-1]+len(upper)
    poses=np.concatenate([v[None],skin.points(v)])
    join=seam(a,b,poses)
    f=np.vstack([fu,fl+len(upper),join])
    if smooth:v,skin=relax(v,skin,f,np.r_[a,b],smooth)
    mesh=trimesh.Trimesh(v,f,process=False)
    if not mesh.is_volume or not mesh.is_watertight or mesh.area_faces.min()<1.e-5:
        raise ValueError("Invalid waist join")
    return mesh,skin,dict(upper=len(upper),lower=len(lower),rings=[len(a),len(b)],height=[z1,z2],
                          smooth=smooth,added=len(join),joint_count=len(skin.names))

CARRIERS={"villager_"+key for key in ("fisher_carry","hunter_carry","lumber_carry",
                                      "miner_carry_gold","miner_carry_stone")}


def transfer(top,source,record,seq,waist):
    import json
    from refine_polish import load_surface,validate_parent
    from refine_source import ASSETS,PixelCentre,discover,output_folder
    from refine_suite import verified
    version,name=source.split("/")
    if not {name,record["name"]}<=CARRIERS or name==record["name"]:
        raise ValueError("Expected distinct compatible workers")
    src=output_folder(version,name)
    if not verified(src):raise ValueError("Unverified motion donor")
    donor=json.loads((src/"report.json").read_bytes())
    unit=discover(ASSETS)[name]
    scale=seq.orbit.meters_per_pixel
    sample=PixelCentre(unit)
    if (json.loads(json.dumps(sample.manifest()))!=donor["registration"] or donor["name"]!=name
            or donor["angle"]!=record["angle"] or donor["bind"]!=record["bind"]
            or scale!=sample.orbit.meters_per_pixel or unit.ms!=seq.unit.ms
            or sample.period!=seq.period or sample.shift!=seq.shift):
        raise ValueError("Incompatible motion donor")
    m=load_surface(src,scale)
    skin=Skin.load(src/"skin.npz")
    validate_parent(src,m,skin,scale)
    out,rig,details=splice(top,(m,skin),*waist)
    details.update(donor=source,hash=donor["hashes"]["walk.glb"])
    return out,rig,details