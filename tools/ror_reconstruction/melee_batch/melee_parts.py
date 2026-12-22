"""Parametric closed solids for the spear, ferrules and articulated harness."""
from melee_io import *
from refine_shield_geometry import loft,arrays,solid,unit,tube
from refine_shield_pose import links
from melee_evidence import origin,axis,choose
from refine_melee_rigid import motion_report
from scipy.ndimage import gaussian_filter

def smooth(a):
    t=np.clip(a,0,1)
    return t*t*(3-2*t)

def palette():
    # Five strips, kept away from the border for bilinear sampling.
    y,x=np.indices((768,768),dtype=float)
    a=x/767*np.pi*2
    r=y/767*6
    m=np.minimum(r.astype(int),5)
    b=r-m
    cols=np.array([[164,106,52],[185,127,64],[137,137,139],[76,50,33],[85,87,94],[130,92,55]],float)
    shades=(.79+.18*np.sin(a+.3)+.04*np.sin(3*a+.26)+.052*np.sin(14*a+.35*np.sin(5*b)))
    gleam=.62+.65*np.maximum(np.sin(a+.3),0)**3+.16*np.cos(a*4)+.09*np.sin(a*7)
    spec=np.isin(m,[1,2,4])
    shades=np.where(spec,gleam,shades)
    shades+=np.where(m==2,.32*np.maximum(np.cos(2*a),0)**16,0.)
    img=np.clip(cols[m]*shades[:,:,None],0,255).astype('uint8')
    props=np.stack([m*0+255,np.where(spec,112,192),np.where(spec,178,4)],axis=2).astype('uint8')
    return img,props

def rings_mesh(w,name,skin,slot,rings,j,labels,poses=None):
    n,m,_=rings.shape
    assert len(labels)==n-1
    v=rings.reshape(-1,3)
    # Independent corner UV rows allow abrupt changes of material at each bead.
    ls=[];uv=[];tri=[]
    for i,strip in enumerate(labels):
        start=len(ls)
        for row in [0,1]:
            for k in range(m+1):
                ls.append((i+row)*m+k%m)
                uv.append([.002+.996*k/m,(strip+.19+.62*row)/6])
        for k in range(m):
            a=start+k
            tri.extend([[a,a+1,a+m+2],[a,a+m+2,a+m+1]])
    for idx,flip in [(0,True),((n-2)*(m+1)*2+m+1,False)]:
        row=0 if flip else -1
        ls.append(len(v));v=np.vstack([v,rings[row].mean(0)])
        uv.append([.5,(labels[row]+.5)/6])
        for i in range(m):
            t=[len(ls)-1,idx+i,idx+(i+1)%m]
            tri.append(t[::-1] if flip else t)
    f=np.array(tri,np.int32);ids=np.array(ls)
    if trimesh.Trimesh(v,ids[f],process=False).volume<0:f=f[:,::-1]
    q=None if poses is None else np.concatenate([poses.reshape(45,-1,3),poses[:,[0,-1]].mean(2)],axis=1)
    w.mesh(name,skin,slot,v,f,np.array(uv),j,ids=ids,q=q)

def spear(w,o,n,slot,rig):
    center,rot,j=rig
    # Straight grain between steel sockets, two leaf blades with a central ridge.
    dims=np.array([[-1.60,.0018,.001,2],[-1.53,.022,.005,2],[-1.439,.035,.009,2],
        [-1.416,.032,.011,2],[-1.384,.017,.013,4],[-1.37,.019,.019,2],
        [-1.30,.020,.020,2],[-1.298,.023,.023,1],[-1.284,.023,.023,1],
        [-1.28,.016,.016,0],[-.103,.016,.016,3],[-.096,.017,.017,3],
        [.096,.017,.017,3],[.103,.016,.016,0],[.419,.016,.016,1],
        [.424,.022,.022,1],[.438,.022,.022,4],[.44,.019,.019,2],
        [.498,.018,.018,2],[.52,.014,.013,2],[.554,.030,.009,2],
        [.578,.031,.009,2],[.644,.021,.005,2],[.734,.0018,.001,2]])
    scal=1.055 if n==names[1] else 1.
    t=dims[:,0];t[t>.4]*=scal
    if n==names[1]:t[t<-1.4]-=.016
    u=unit(np.cross(np.array([1.,0,0]),axis))
    a=unit(np.cross(axis,u))
    phi=np.arange(24)*np.pi/12
    ridges=1/(np.abs(np.cos(phi))+np.abs(np.sin(phi)))
    d=origin+t[:,None,None]*axis+np.where((dims[:,1]>dims[:,2])[:,None,None],ridges[None,:,None],1)*(
      u*np.cos(phi)[None,:,None]*dims[:,1,None,None]+a*np.sin(phi)[None,:,None]*dims[:,2,None,None])
    rings_mesh(w,'Spear',2,slot,d,j,dims[:-1,3])

def tracking(n,w):
    s=w.s
    ids=choose(n,s)
    o=s.items['Driver']
    x=o.v[ids]-origin
    t=x@axis
    # Fit the principal line in all 45 poses. Do not copy the noisy twist of a thin rod.
    obs=o.q[:,ids]
    a=unit(((t-t.mean())[None,:,None]*obs).mean(1))
    R=links(axis,a)
    c=obs.mean(1)-R@x.mean(0)
    j=w.bone(2,'driver.WeaponGrip',origin,R,c)
    rep=motion_report(o.v[ids],o.q[:,ids])
    (dest/n/'weapon-baseline.json').write_text(json.dumps(rep,indent=2))
    print('original spear drift',rep['max_error'],flush=True)
    return c,R,j

def cut(o):
    v,iv=np.unique(o.v,axis=0,return_inverse=True)
    hand=solid(v,iv.reshape(-1)[o.f])
    side=unit(np.cross(axis,[1.,0.,0.]))
    def path(ts,rads,tag,n=24):
        p=origin+np.array(ts)[:,None]*axis
        return loft(tube(p,rads,side,n),tag)
    # Trim both halves clear of the head. Remove old irregular wrist fragments
    # inside the replacement knuckles before making the common cylindrical bore.
    for sign,limit in [(-1,1.76),(1,.93)]:
        hand-=path(sign*np.array([.0575,.14,.23,.54,1.,1.16,limit if sign<0 else 1.2]),
            [.065,.052,.044,.044,.055,.091,.092],100000)
    hand=max(hand.decompose(),key=lambda m:m.volume())
    ts=[-.081,-.079,-.075,-.071,-.067]
    rs=[.012,.025,.042,.053,.058]
    for k in range(4):
        t=-.064+.032*k
        ts.extend([t,t+.007,t+.016,t+.026,t+.031])
        rs.extend([.059,.063,.065,.063,.0595])
    ts.extend([.066,.071,.075,.079,.081]);rs.extend([.058,.053,.042,.025,.012])
    theta=np.arange(32)*np.pi/16
    a=unit(np.cross([1.,0.,0.],axis))
    b=unit(np.cross(axis,a))
    # Flatten the palm toward the wrist, round the outer knuckles and cup the thumb.
    weight=np.clip(np.sin(theta)*.6+.7,.15,1.)
    radii=.057+(np.array(rs)[:,None]-.057)*weight
    radii[np.array(rs)<.058]=np.array(rs)[np.array(rs)<.058,None]
    hh=np.array(ts)[:,None,None]*axis+origin
    pad=radii[:,:,None]*(np.cos(theta)[None,:,None]*a*1.12+np.sin(theta)[None,:,None]*b*.97)
    hand+=loft(hh+pad*1.018,200000)
    anchor=origin+np.array([-.052,-.049,-.038,-.014,.01,.021])[:,None]*axis
    tip=anchor+np.array([.025,.043,.053,.058,.06,.056])[:,None]*b+np.array([.038,.036,.023,.004,-.009,-.014])[:,None]*a
    hand+=loft(tube(tip,[.023,.028,.027,.025,.021,.01],b,20),240000)
    hand-=path([-.17,-.075,-.057,0,.057,.075,.17],[.047,.024,.021,.0206,.021,.024,.047],300000,29)
    obj=max(hand.decompose(),key=lambda m:m.volume())
    v,f,g=arrays(obj)
    return v,f,g

def driver(n,w,rig,rgb,box_adjust=None):
    o=w.s.items['Driver']
    v,f,t=cut(o)
    x=v-origin
    a=x@axis
    r=np.linalg.norm(np.cross(x,axis),axis=1)
    near=cKDTree(o.v).query(v)[1]
    c,R,j=rig
    w0=smooth((.213-np.linalg.norm(x,axis=1))/.107)
    q=v+o.q[:,near]-o.v[near]
    q=q*(1-w0[:,None])+((x@R.transpose(0,2,1))+c[:,None])*w0[:,None]
    joints=o.j[near].copy();weights=o.w[near].copy()
    jj=w0>.68
    joints[jj]=[j,0,0,0];weights[jj]=[1,0,0,0]
    if box_adjust is not None:q=box_adjust(v,q)
    side=2048
    atlas=np.empty((side,side,3),np.uint8)
    atlas[:]=[122,85,62];atlas[:len(rgb),:len(rgb)]=rgb
    # New knuckle strip with four separated digit highlights and a shadowed inner palm.
    y,z=np.indices((244,440),dtype=float)
    h=(y-122)/115*.09
    d=(z-220)/213
    fac=.88+.16*d+.12*np.cos((h+.048)/.032*2*np.pi)-.13*np.exp(-((np.cos(h/.032*np.pi))/0.25)**2)
    atlas[1798:2042,:440]=np.clip(fac[:,:,None]*[193,137,101],0,255).astype('uint8')
    atlas[1840:1960,470:615]=[87,51,36]
    uv=np.zeros((len(f),3,2))
    old=t<100000
    va=o.v[o.f[t[old]]]
    bc=np.stack([trimesh.triangles.points_to_barycentric(va,v[corner]) for corner in f[old].T],axis=1)
    uv[old]=(bc@o.uv[o.f[t[old]]])*(len(rgb)-1)
    uv[~old]=np.column_stack([np.clip(220+x[:,2]*1900-x[:,0]*1050,9,430),
                                    1920+np.clip(a*115/.09,-111,111)])[f[~old]]
    uv[t>=300000]=[526,1900]
    uv/=side-1
    key=np.vstack([f.ravel(),np.rint(uv.reshape(-1,2).T*1.e6)]).T.astype(int)
    _,idx,inv=np.unique(key,axis=0,return_index=True,return_inverse=True)
    ids=f.ravel()[idx]
    uv=uv.reshape(-1,2)[idx]
    w.image(atlas,3)
    w.mesh('Driver',2,2,v,inv.reshape(-1,3),uv,joints,ids=ids,q=q,old=o,weights=weights)
    print('cut',len(v),len(f),'minimum edge',cKDTree(v).query(v,k=2)[0][:,1].min(),flush=True)
