"""Fit the four fixed supports without moving the open box, rail or occupant."""
import numpy as np

from refine_joinery import check_metric


# Displacement of each cross-section in registered pixels followed by the
# 2 by 2 change in its local horizontal basis. The left posts are mirrored.
REAR = (
    (3.46828979,3.70221908,1.50493085,0.27633372,0.63552484,-0.37061907,0.41388176),
    (3.32186844,3.91482258,1.71438804,0.2690584,0.5394819,-0.3693343,0.40303436),
    (2.48251665,3.7878574,2.28100345,0.20604761,0.24710117,-0.3286302,0.32307956),
    (0.23631682,1.94466311,3.63184796,-0.09867886,-0.22788216,-0.27449108,0.09983213),
    (-0.85578536,0.6885143,1.15368471,-0.36029884,-0.24491671,-0.15010698,0.02976394),
    (-1.91064271,0.42060631,0.12923452,-0.3331173,-0.1962128,0.01812164,0.03905957),
    (-1.95699462,0.39858609,0.09274338,-0.32314176,-0.18208836,0.02662554,0.0395547),
    (-1.97300938,0.37992102,0.06909587,-0.31318574,-0.16929517,0.03185089,0.03959466),
    (-1.97354195,0.37660926,0.06552147,-0.31128218,-0.1669826,0.03259385,0.03956311),
)
FRONT = (
    (3.33896221,-1.69490588,0.63644868,0.54664714,-0.33259314,0.0995364,0.12041681),
    (3.23523807,-1.83720195,0.83471312,0.53050057,-0.34362132,0.12434787,0.13577117),
    (2.49509172,-2.01410708,1.1903838,0.40861017,-0.32569237,0.18280646,0.16465338),
    (0.58457302,-2.38408325,0.80991883,0.08361892,-0.40922849,0.29100659,0.26889608),
    (0.06390191,-2.27432391,-0.48401243,-0.00216643,-0.59881576,0.25774984,0.36823239),
    (-0.00234134,-0.33600573,-0.91774864,-0.00325737,-0.20240957,0.09510717,0.31378015),
    (-0.00086395,0.56588859,-0.66366999,-0.00083061,0.02785638,0.03534729,0.22571896),
    (-0.00056985,0.68828145,-0.59364064,-0.00052966,0.05788526,0.02552083,0.20153278),
    (-0.00049135,0.71701549,-0.5710317,-0.0004527,0.06496547,0.02276661,0.19358387),
)
# Seat offsets at the first ring of each trim. Imported fittings are asymmetric.
SEATS = (-.24,.34,-1.,-1.,-.24,.34,-.55,-.50)


def layout(v,tags):
    posts=np.flatnonzero(tags=="Upright")
    if len(posts)!=720 or np.count_nonzero(tags=="Trim")!=400:
        raise ValueError("Check supports and trim on the fitted archer")
    for i,post in enumerate(posts.reshape(4,180)):
        side=-1 if i<2 else 1
        front=bool(i%2)
        if np.any(v[post,0]*side<=0.) or (v[post,1].mean()<50.)!=front:
            raise ValueError("Wrong support order")
        n=10 if front else 12
        trims=np.flatnonzero((tags=="Trim")&(v[:,0]*side>0.)&((v[:,1]<50.)==front))
        span=(6 if front else 3)*n+2
        if len(trims)!=2*span:raise ValueError("Missing or swapped fittings")
        yield side,front,post,trims.reshape(2,span),n


def reshape(v,tags):
    q=v.copy()
    for i,(side,front,post,trims,n) in enumerate(layout(v,tags)):
        mirror=np.array([side,1.,1.])
        ix=post[np.argsort(v[post,2])].reshape(9,20)
        ring=v[ix]*mirror
        # At the rear mounting face the second ring has a 0.0913 px bevel.
        if np.max(np.ptp(ring[:,:,2],axis=1))>.10 or np.any(np.diff(ring[:,0,2])<=0.):
            raise ValueError("Check support sections")
        params=np.asarray(FRONT if front else REAR)
        offset=ring-ring.mean(axis=1,keepdims=True)
        moved=ring+params[:,None,:3]
        moved[:,:,:2]+=offset[:,:,:2]@params[:,3:].reshape(-1,2,2)
        if np.any(np.diff(moved[:,0,2])<=0.):raise ValueError("Folded post")
        q[ix]=moved*mirror
        for j,trim in enumerate(trims):
            # Spread the shift over the lower sections, keeping the top cap fixed.
            weight=.65**np.arange((len(trim)-2)//n)
            weight[-1]=0.
            q[trim,2]+=SEATS[i*2+j]*np.r_[np.repeat(weight,n),1.,0.]
    return q


def apply(source,body,rig,shape,points,tags):
    from night_worker import sha
    from refine_suite import verified
    from refine_fit import Skin
    from refine_legs import skin_points
    if source.name!="chariot_archer" or not verified(source):
        raise ValueError("Check the standing archer with front stays")
    other=Skin.load(source/"skin.npz")
    with np.load(source/"standing.npz") as parts,np.load(source/"correction.npz") as raw, \
            np.load(source/"surface.npz") as surf:
        checks=[(body.vertices,raw["base"]),(body.faces,surf["f"]),(points,raw["points"]),
                (tags,parts["roles"]),(shape,raw["shape"])]
        checks.extend((getattr(other,k),val) for k,val in vars(rig).items())
        if any(not np.array_equal(a,b) for a,b in checks) or "Brace" not in tags:
            raise ValueError("Different assembly before fitting supports")
    pos=reshape(body.vertices,tags)
    model=body.copy()
    model.vertices=pos
    if not model.is_volume or model.area_faces.min()<1.e-7:raise ValueError("Invalid supports")
    metric=check_metric(body.vertices,pos,body.faces)
    moved=np.any(pos!=body.vertices,axis=1)
    if (set(tags[moved])!={"Upright","Trim"} or np.any(shape[:,moved])
            or not np.all(rig.ids[moved,0]==rig.names.index("Detail.Frame"))
            or not np.all(rig.weights[moved,0]==1.)):
        raise ValueError("Unexpected moving surface")
    actual=points.copy()
    actual[:,moved]=skin_points(pos[moved],rig.ids[moved],rig.weights[moved],rig.joints,rig.world,rig.pos)
    counts={t:int((moved&(tags==t)).sum()) for t in ("Upright","Trim")}
    info=dict(source=sha(source/"walk.glb"),version=source.parent.name,rest=metric,changed=counts)
    return model,actual,info