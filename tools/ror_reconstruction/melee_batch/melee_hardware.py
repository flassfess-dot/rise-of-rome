"""Mount rigid parts on their own joints and fit shoulder connectors in shaft coordinates."""
from melee_parts import *
from melee_writer import normals

def rigid(w,key,v,j,keep=None):
    o=w.s.items[key]
    p=w.t['meshes'][w.t['nodes'][o.node]['mesh']]['primitives'][0]
    attr=p['attributes']
    if keep is None:keep=np.ones(len(o.f),bool)
    ids,inv=np.unique(o.f[keep],return_inverse=True)
    f=inv.reshape(-1,3)
    v=v[ids]
    _,first,iv=np.unique(v,axis=0,return_index=True,return_inverse=True)
    iv=iv.reshape(-1)
    nv=normals(v[first],iv[f])[iv]
    w.put(p['indices'],f.ravel())
    w.put(attr['POSITION'],v@TO_GLTF.T)
    w.put(attr['NORMAL'],nv@TO_GLTF.T)
    w.put(attr['JOINTS_0'],np.tile([j,0,0,0],(len(v),1)))
    w.put(attr['WEIGHTS_0'],np.tile([1.,0,0,0],(len(v),1)))
    for k in ['TEXCOORD_0','TEXCOORD_1']:
        w.put(attr[k],o.uv[ids])
    for m in p['targets']:
        for k in m.values():w.put(k,np.zeros_like(v))

def chassis(n,w,slot):
    s=w.s
    frame=s.items['Wooden floor'].j[0,0]
    box=s.items['Painted box'].v.copy()
    if n==names[1]:
        x,y,z=box.T
        box[:,1]+=.019*np.clip((z-.585)/.215,0,1)*np.clip((1.28-z)/.15,0,1)*np.clip((.55-y)/.21,0,1)
    rigid(w,'Painted box',box,frame)
    if 'Hubs' in s.items:rigid(w,'Hubs',s.items['Hubs'].v,frame)
    if n==names[1]:
        for side in ['L','R']:
            key='Wheel.'+side+' rim'
            o=s.items[key];j=o.j[0,0]
            v,iv=np.unique(o.v,axis=0,return_inverse=True)
            fi=iv.ravel()[o.f]
            m=trimesh.Trimesh(v,fi,process=False)
            blade,rim=sorted(trimesh.graph.connected_components(m.edges_unique,nodes=np.arange(len(v))),key=len)
            keep=np.isin(fi,blade).all(axis=1)
            assert np.array_equal(~keep,np.isin(fi,rim).all(axis=1))
            rigid(w,key,o.v,j,~keep)
            scythe(w,'Scythe.'+side,j,slot,v[blade])

def harness(n,w,slot):
    s=w.s
    twin=n==names[1]
    bar=s.items['Drawbar' if twin else 'Shafts']
    j=bar.j[0,0]
    r,t=s.joint[1];r=r[:,j];t=t[:,j]
    bounds=[]
    for sign,side in [(-1,'R'),(1,'L')]:
        h=s.items['Horse.'+side if twin else 'Horse']
        poses=np.concatenate([h.v[None],(h.q-t[:,None])@r])
        y=-1.372
        z=1.308 if twin else 1.388
        b=poses[:,:,0]*sign
        region=(abs(poses[:,:,1]-y)<.071)&(abs(poses[:,:,2]-z)<.072)
        if twin:
            edge=np.min(np.where(region,b,1.),axis=1)-.006
            edge=np.clip(edge,.052,.25)
        else:
            edge=np.max(np.where(region,b,.24),axis=1)+.009
            edge=np.clip(edge,.305,.371)
        bounds.append(edge)
    def attach(name,d,labels):
        poses=d[1:]@r.transpose(0,2,1)[:,None]+t[:,None,None]
        rings_mesh(w,name,1,slot,d[0],j,labels,poses)
    phase=np.arange(20)*np.pi/10
    if twin:
        # A continuous bow seats just above the drawbar. Keep the two end bindings
        # on the tack surface as both animals move independently.
        def curve(a,b):
            out=[]
            for sign,edge in [(-1,a),(1,b)]:
                x=np.array([.0,.026,.031,.034,.037])+.0
                x=np.r_[x,.037+(edge-.037)*np.array([.28,.6,.70,.9,1.])]
                z=1.294+.014*(x/edge)**1.85
                rr=np.array([.03,.03,.031,.031,.024,.024,.024,.027,.027,.022])
                rings=np.stack(np.broadcast_arrays(sign*x[:,None],y+rr[:,None]*np.cos(phase),z[:,None]+rr[:,None]*np.sin(phase)),axis=-1)
                out.append(rings)
            return np.vstack([out[0][:0:-1],out[1]])
        d=np.stack([curve(a,b) for a,b in zip(*bounds)])
        labels=[4,2,2,1,0,0,1,4,3]
        attach('Yoke',d,labels+labels[::-1])
        for sign,side in [(-1,'R'),(1,'L')]:
            h=s.items['Horse.'+side]
            poses=np.concatenate([h.v[None],(h.q-t[:,None])@r])
            m=(abs(poses[:,:,1]-y)<.077)&(abs(poses[:,:,2]-1.294)<.077)
            edges=np.max(np.where(m,poses[:,:,0]*sign,.83),axis=1)+.009
            def hook(a):
                dx=np.array([0.,.008,.022,.033,.075,.102,.114,.122,.133,.139])
                z=np.array([1.294,1.294,1.294,1.296,1.310,1.336,1.353,1.363,1.371,1.374])
                rr=np.array([.018,.027,.027,.021,.018,.016,.018,.024,.021,.012])
                return np.stack(np.broadcast_arrays(sign*(a+dx[:,None]),y+rr[:,None]*np.cos(phase),z[:,None]+rr[:,None]*np.sin(phase)),axis=-1)
            attach('Yoke hook.'+side,np.stack([hook(a) for a in edges]),[4,2,4,0,1,1,4,2,4])
    else:
        for sign,side,edges in zip([-1,1],['R','L'],bounds):
            def curve(edge):
                x=np.array([edge,edge+.004,.4-.2*(.385-edge),.397,.414,.433,.443,.463,.481,.485])
                z=np.array([1.395,1.395,1.391,1.388,1.386,1.386,1.387,1.395,1.406,1.41])
                rr=np.array([.017,.024,.024,.030,.034,.032,.021,.015,.020,.013])
                return np.stack(np.broadcast_arrays(sign*x[:,None],y+rr[:,None]*np.cos(phase),z[:,None]+rr[:,None]*np.sin(phase)),axis=-1)
            d=np.stack([curve(a) for a in edges])
            attach('Harness pin.'+side,d,[3,1,1,4,1,1,0,1,1])
    print('hardware',np.round(np.percentile(bounds,[0,50,100],axis=1),4).tolist(),flush=True)

def scythe(w,name,j,slot,ref):
    # Axle spindle, leaf point and two swept, opposing blades. Estimate the
    # orientation independently at each original mounting point.
    sign=np.sign(ref[:,0].mean())
    c=np.array([0.,.85,.506])
    d=ref-c
    along=np.array([sign,0.,0.])
    radius=np.linalg.norm(d[:,1:],axis=1)
    a=np.linalg.svd(d[radius>.18,1:],full_matrices=False)[2][0]
    direction=np.r_[0.,a]
    normal=np.cross(along,direction)
    phase=np.arange(20)*np.pi/10
    # A rhombic section with a thick central spine and two honed edges.
    cosa=np.cos(phase)[:,None]
    sina=np.sin(phase)[:,None]
    edge=1/(abs(cosa)+abs(sina))
    def section(center,u,rad,h,ridge):
        s=np.where(np.asarray(ridge)[:,None,None],edge[None],1.)
        return center[:,None]+s*(cosa*np.array(rad)[:,None,None]*u[:,None]+sina*np.array(h)[:,None,None]*normal)
    lengths=np.array([.899,.907,.926,.929,.949,.961,1.005,1.025,1.06,1.075,1.101,1.116,1.167,1.182,1.196,1.284,1.344,1.57,1.589])
    rad=np.array([.042,.057,.058,.054,.054,.046,.032,.031,.038,.047,.048,.052,.045,.032,.032,.04,.034,.004,.001])
    h=rad.copy();h[-5:]=[.023,.017,.013,.002,.001]
    rings=section(c+lengths[:,None]*along,np.tile(direction,(len(rad),1)),rad,h,lengths>1.18)
    obj=loft(rings,1000)
    for side in (-1,1):
        alpha=np.linspace(.075,1.625,21)
        x=1.065+.206*np.sin(alpha)
        y=.012+.314*(1-np.cos(alpha))
        mid=c+along*x[:,None]+direction*y[:,None]*side
        u=unit(np.cross(normal,np.gradient(mid,axis=0)))
        wd=np.interp(alpha,[.075,.23,.49,.8,1.2,1.36,1.55,1.625],[.029,.026,.018,.017,.023,.03,.021,.005])
        thick=np.interp(alpha,[.075,.35,.92,1.43,1.625],[.022,.019,.016,.012,.005])
        piece=loft(section(mid,u,wd,thick,alpha>0),2000 if side==1 else 4000)
        obj+=piece
    v,f,t=arrays(obj)
    nv=normals(v,f)
    x=abs(v[:,0]);r=np.linalg.norm(v[:,1:]-c[1:],axis=1)
    shine=smooth((x-1.11)/.26)+.5*smooth((r-.21)/.1)
    hot=.37+.27*nv[:,2]+.18*abs(nv[:,0])+.14*shine
    tone=np.where((x<1.17)&(r<.057)&(abs(x-1.074)>.012)&(abs(x-.927)>.009),4,2)
    uv=np.c_[np.clip(hot*.32,.01,.238),(tone+.49)/6]
    print('scythe',name,len(v),len(obj.decompose()),flush=True)
    assert len(obj.decompose())==1
    w.mesh(name,1,slot,v,f,uv,j)
