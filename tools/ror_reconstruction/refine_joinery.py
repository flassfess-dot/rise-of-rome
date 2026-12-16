"""Cross sections fitted to the entire archer walk, in the coordinates of the registered cart."""
import numpy as np


# Ring translations (x,y,z) in pixels. Mirror x for the left shaft, brace and timbers.
# Hitch sections use separate transverse and longitudinal scale changes. Brace and
# fittings use one radial scale change. The two timber tapers are absolute offsets.
HITCH = (
    (0.0,0.0,0.0,0.0,0.0),
    (2.582682,3.013639,2.017744,1.220045,0.490806),
    (0.329717,1.663909,1.36123,0.841221,0.377944),
    (-1.843378,-0.812408,-0.707619,0.42508,0.311706),
    (-2.400825,-3.436961,-0.781672,0.353529,0.358283),
    (-2.763038,-4.672804,0.734143,0.370692,0.374863),
    (-2.924856,-5.271578,0.937641,0.524126,0.543522),
    (-2.250702,-2.739988,1.29025,0.382448,0.647476),
    (-0.914649,-0.474833,0.646142,0.275428,0.422687),
    (0.0,0.0,0.0,0.0,0.0),
)
BRACKET = (
    (0.0,0.0,0.0,0.0),
    (-3.4749,1.3515,-5.0225,0.537336),
    (-8.7613,-1.7391,4.2937,0.537336),
    (0.0,0.0,0.0,0.0),
)
INNER = (
    (-0.049931,-5.088147,0.349306,0.529605,1.292295),
    (-0.440535,-4.121351,1.83713,0.900137,1.741056),
    (-0.907276,-4.503074,2.10276,1.43381,2.111561),
    (-0.33043,-4.388254,-0.043642,0.735235,1.238842),
    (0.710001,-1.206917,0.197114,0.577135,0.564184),
    (-0.219673,0.265359,1.825441,1.290258,-0.032418),
    (-3.101146,0.417264,1.890188,1.153238,-0.360379),
    (-0.353505,-0.876783,0.686944,0.482106,-0.181257),
    (0.687817,-1.254062,0.069932,0.889497,-0.549925),
    (0.102263,-1.551877,0.001856,1.761002,-1.084426),
    (0.002866,-0.720058,1.2e-05,0.85174,-0.524474),
    (0.0,0.0,0.0,0.0,0.0),
)
OUTER = (
    (-0.866945,0.436704,2.190567,1.276485,1.917591),
    (0.150732,2.196097,1.019626,0.672968,0.926516),
    (1.629798,2.009385,0.596739,0.563376,0.048945),
    (1.55671,1.967834,0.402553,1.018095,-0.502272),
    (0.255316,1.400476,0.823656,0.567203,-1.144414),
    (0.347071,0.254124,1.454302,1.200586,-0.954153),
    (2.39783,-1.39318,0.347909,3.054589,-0.668776),
    (2.101793,-1.723816,-0.132566,2.533392,-0.196905),
    (0.621805,-0.652726,-0.025455,1.247763,0.011188),
    (0.059348,-0.068758,-0.000676,1.093572,0.003939),
    (0.001506,-0.001793,-4e-06,0.495497,0.000121),
    (9e-06,-1.1e-05,-0.0,0.055957,1e-06),
    (0.0,0.0,0.0,0.0,0.0),
)
BACK_A = (
    (0.0,0.0,0.0,0.0),
    (0.51765,1.61045,-0.74645,0.281477),
    (0.648705,-0.964184,0.574248,0.090022),
)
FRONT_A = (
    (0.0,0.0,0.0,0.0),
    (0.30416,-0.413143,0.051651,-0.011416),
    (0.865224,-1.055758,0.090853,-0.100724),
    (1.448877,-2.127523,0.04,-0.208134),
    (1.330283,-2.77884,-0.0317,-0.100724),
    (1.284535,-2.484361,0.144,-0.011416),
)
BACK_B = (
    (0.0,0.0,0.0,0.0),
    (1.01745,-3.26795,-0.34175,0.281477),
    (0.890578,-0.154954,-0.242781,0.090022),
)
FRONT_B = (
    (0.0,0.0,0.0,0.0),
    (-0.392709,-0.284706,-0.052349,-0.011416),
    (-1.122484,-0.786922,-0.117147,-0.100724),
    (-1.893477,-1.967097,-0.272,-0.208134),
    (-1.741142,-2.697995,-0.4477,-0.100724),
    (-1.680284,-2.45189,-0.376,-0.011416),
)
BACK_C = (
    (0.0,0.0,0.0,0.0),
    (0.9129,1.264625,-1.75185,0.189919),
    (1.214979,-0.271368,-0.302691,0.07082),
)
FRONT_C = (
    (0.0,0.0,0.0,0.0),
    (-2.215742,1.268204,-3.41111,0.272491),
    (-2.134559,2.033093,-2.778722,-0.016012),
    (-2.265109,1.822395,0.028014,-0.068676),
    (-2.736047,1.088961,1.811117,0.022835),
    (-1.195919,2.112244,-1.715028,0.018949),
)
BACK_D = (
    (0.0,0.0,0.0,0.0),
    (-0.5508,-2.333075,-1.10415,0.189919),
    (0.607151,-0.39647,-1.079442,0.07082),
)
FRONT_D = (
    (0.0,0.0,0.0,0.0),
    (1.79128,-0.395454,3.380653,0.272491),
    (2.429227,-0.405859,5.356614,-0.016012),
    (1.499669,-1.521462,6.159697,-0.068676),
    (0.474416,-2.280213,5.599803,0.022835),
    (0.081521,-1.462837,0.07516,0.018949),
)


def section(vertices,profile,sides,side=1.,timber=False):
    """Keep triangle order and the original seam, including both cap fans."""
    rows=np.asarray(profile,float)
    if vertices.shape!=(len(rows)*sides+2,3) or side not in (-1,1):
        raise ValueError("Check section bounds")
    ring=vertices[:-2].reshape(-1,sides,3)
    radial=ring-ring.mean(1,keepdims=True)
    shift=rows[:,:3]*[side,1.,1.]
    if timber:
        expand=np.sign(radial)*rows[:,None,[3,3,4]]*[1.,0.,1.]
    elif rows.shape[1]==5:
        expand=radial*rows[:,None,[3,4,4]]
    else:
        expand=radial*rows[:,None,3:4]
    delta=np.vstack([(shift[:,None]+expand).reshape(-1,3),shift[[0,-1]]])
    return vertices+delta


def sections(v,tags):
    q=v.copy()
    ends=[]
    def pair(label,start,profile,sides,timber=False):
        span=sides*len(profile)+2
        order=np.flatnonzero(tags==label)[start:start+2*span]
        if len(order)!=2*span:raise ValueError("Missing paired member")
        for s,ix in zip((-1,1),order.reshape(2,-1)):
            if np.any(v[ix,0]*s<=0.):raise ValueError("Mirrored part order changed")
            q[ix]=section(v[ix],profile,sides,s,timber)
            if label=="Hitch":ends.append((ix,None))
    pair("Hitch",0,HITCH,12)
    pair("Rail",1046,BRACKET,12)
    pair("Frame",74,INNER,8,True)
    pair("Frame",270,OUTER,8,True)
    index=np.flatnonzero(tags=="Trim")
    for rear,front in [(BACK_A,FRONT_A),(BACK_B,FRONT_B),(BACK_C,FRONT_C),(BACK_D,FRONT_D)]:
        for profile,n in [(rear,12),(front,10)]:
            k=len(profile)*n+2
            q[index[:k]]=section(v[index[:k]],profile,n)
            index=index[k:]
    if len(index):raise ValueError("Unexpected post trim")
    # Leave a small clearance at the two flanks where float32 rounding on
    # the long wall triangles could put the wall through the front post.
    mask=tags=="Body"
    x,y,z=v[mask].T
    q[mask,0]-=.06*np.sign(x)*np.exp(-.5*((y-36.)/11.)**2-.5*((z-96.)/46.)**2)
    return q,ends


def check_metric(old,new,faces):
    a,b,c=faces.T
    i,j=np.r_[a,b,c],np.r_[b,c,a]
    original=np.cross(old[b]-old[a],old[c]-old[a])
    actual=np.cross(new[b]-new[a],new[c]-new[a])
    area=(actual*original).sum(1)/np.square(original).sum(1)
    lengths=np.linalg.norm(new[i]-new[j],axis=1)/np.linalg.norm(old[i]-old[j],axis=1)
    if not (.30<area.min() and .5<lengths.min()<=lengths.max()<2. and
            np.max(np.linalg.norm(new-old,axis=1))<14.):
        raise ValueError("Invalid change in surface metric")
    return dict(area_min=float(area.min()),edge_min=float(lengths.min()),edge_max=float(lengths.max()))


def apply(source,body,rig,shape,points,tags):
    from night_worker import sha
    from refine_suite import verified
    from refine_fit import Skin
    from refine_hitch import link_stats
    from refine_legs import skin_points
    if source.name!="chariot_archer" or not verified(source):raise ValueError("Check joinery reference")
    other=Skin.load(source/"skin.npz")
    with np.load(source/"standing.npz") as parts,np.load(source/"correction.npz") as raw, \
            np.load(source/"surface.npz") as surf:
        checks=[(body.vertices,raw["base"]),(body.faces,surf["f"]),(points,raw["points"]),
                (tags,parts["roles"]),(shape,raw["shape"])]
        checks.extend((getattr(other,k),val) for k,val in vars(rig).items())
        if any(not np.array_equal(a,b) for a,b in checks):raise ValueError("Different pre-joinery model")
    model=body.copy()
    pos,ends=sections(body.vertices,tags)
    model.vertices=pos
    if not model.is_volume or model.area_faces.min()<1.e-7:raise ValueError("Invalid timbers")
    metric=check_metric(body.vertices,pos,body.faces)
    moved=np.any(pos!=body.vertices,axis=1)
    kinds={"Hitch","Body","Rail","Trim","Frame"}
    if set(tags[moved])!=kinds or np.any(shape[:,moved]):raise ValueError("Unexpected moving surface")
    keep=np.concatenate([np.r_[ix[:12],ix[-14:]] for ix,_ in ends])
    if moved[keep].any():raise ValueError("Loose ends")
    actual=points.copy()
    actual[:,moved]=skin_points(pos[moved],rig.ids[moved],rig.weights[moved],rig.joints,rig.world,rig.pos)
    info=link_stats(model,actual,tags,ends)
    counts={t:int((moved&(tags==t)).sum()) for t in sorted(kinds)}
    info.update(source=sha(source/"walk.glb"),version=source.parent.name,rest=metric,changed=counts)
    return model,actual,info


def export(source,base,parent,body,rig,shape,tags,scale):
    """Reuse the checked UV layout without re-packing islands when timbers change shape."""
    import json
    from rig_gltf import read_mesh
    from refine_coach_paint import field_map
    from refine_opening_uv import write
    original=source/"unpainted.glb"
    record=json.loads((source/"corrective.json").read_bytes())
    original_size=write(original,base,parent,body,rig,shape,np.arange(len(body.vertices)),
                        np.arange(len(body.faces)),scale,extent=0)
    _,_,old,uv,tex=read_mesh(source/"walk.glb")
    _,_,tri,coords,_=read_mesh(base)
    if len(tex)!=original_size or not np.array_equal(old,tri) or not np.array_equal(uv,coords):
        raise ValueError("Check original charts")
    mapping=field_map(base,body,tags,rig,scale)[-1]
    return tex,record["standing"]["tile"],record["texture"],mapping