"""Keep the plated head of each horse. Recover independent hind limbs and tail
from the gait-matched single team rather than an occluded multi-view hull.
"""
from melee_io import *
from scipy.sparse import coo_matrix,diags
from scipy.spatial.distance import cdist

def section(o,level,head,shift):
    v,ix,iv=np.unique(o.v,axis=0,return_index=True,return_inverse=True)
    f=iv.reshape(-1)[o.f]
    keep=(-v[:,1]+(v[:,2]-1.1)*.86>level)==head
    ff=keep[f].all(1)
    g=trimesh.graph.connected_components(trimesh.geometry.faces_to_edges(f[ff]),min_len=3)
    core=max(g,key=len)
    mask=np.isin(f,core).all(1)
    ids,inv=np.unique(f[mask],return_inverse=True)
    tri=inv.reshape(-1,3)
    edge=trimesh.geometry.faces_to_edges(tri)
    uniq,j,n=np.unique(np.sort(edge,axis=1),axis=0,return_index=True,return_counts=True)
    boundary=edge[j[n==1]]
    chain={x:y for x,y in boundary}
    loop=[boundary[0,0]]
    while chain[loop[-1]]!=loop[0] and len(loop)<=len(boundary):loop.append(chain[loop[-1]])
    assert len(loop)==len(boundary)
    out=SimpleNamespace(loop=np.array(loop),q=o.q[:,ix[ids]].astype(float)+shift,v=v[ids].astype(float)+shift,
        f=tri,uv=o.uv[o.f[mask]].astype(float),source=ix[ids])
    return out

def join(a,b):
    # Minimum-length triangulation of the two opposite boundary cycles.
    i,j=a.loop,b.loop[::-1]
    d=cdist(a.v[i],b.v[j])
    first,second=np.unravel_index(d.argmin(),d.shape)
    i,j=np.roll(i,-first),np.roll(j,-second)
    m,n=len(i),len(j)
    i,j=np.r_[i,i[0]],np.r_[j,j[0]]
    d=cdist(a.v[i],b.v[j])
    dist=np.ones_like(d)*1e10
    dist[0,0]=0
    for u in range(m+1):
        for v in range(n+1):
            if u+v:dist[u,v]=d[u,v]**2+min(dist[u-1,v] if u else np.inf,dist[u,v-1] if v else np.inf)
    j=j+len(a.v)
    s=[]
    while m+n:
        if not n or (m and dist[m-1,n]<dist[m,n-1]):
            s.append([i[m],i[m-1],j[n]])
            m-=1
        else:
            s.append([j[n-1],j[n],i[m]])
            n-=1
    return np.array(s)

def reflow(v,q,f,ids):
    # Relax only the saddle between the body and the neck in all keys.
    lines=trimesh.geometry.faces_to_edges(f)
    adj=coo_matrix((np.ones(len(lines)),lines.T),shape=(len(v),len(v))).tocsr()
    adj=diags(1/np.asarray(adj.sum(1)).ravel())@adj
    factor=np.zeros(len(v));factor[ids]=.57
    for value in [.33,.19,.09,.04]:
        factor[((adj@factor)>0)&(factor==0)]=value
    k=np.nonzero(factor)[0]
    points=np.concatenate([v[None],q]).transpose(1,0,2).copy().reshape(len(v),-1)
    for _ in range(13):
        points[k]+=factor[k,None]*(adj[k]@points-points[k])
    poses=points.reshape(len(v),46,3).transpose(1,0,2)
    return poses[0].copy(),poses[1:].copy()

def restore(o,ref,side,lo=1.77,hi=1.85):
    shift=np.array([.524*side,0,0])
    a=section(ref,lo,False,shift)
    b=section(o,hi,True,np.zeros(3))
    bridge=join(a,b)
    f=np.vstack([a.f,b.f+len(a.v),bridge]).astype(np.int32)
    v=np.vstack([a.v,b.v])
    q=np.concatenate([a.q,b.q],axis=1)
    v,q=reflow(v,q,f,np.unique(bridge))
    # A gentle compression at the rearward extreme clears the rim without
    # pulling the outer feet toward the centre line of the team.
    for points in [v,q]:
        y=points[...,1]
        y-=.35*np.logaddexp(0.,(y-.201)/.09)*.09
    m=trimesh.Trimesh(v,f,process=False)
    assert m.is_watertight and m.is_winding_consistent and m.volume>0
    return SimpleNamespace(v=v,q=q,f=f,head=b,body=a,bridge=bridge)

def new_uv(o,team):
    parts=[team.body.uv*1791,team.head.uv*1791+[1792,0]]
    bridge=np.full((len(team.bridge),3,2),[1950.,1440.])
    # Soft neck return below the metal cap, with a baked shadow along the jaw.
    p=team.v[team.bridge]
    bridge[:,:,0]=2080+np.clip((p[:,:,2]-1.20)*430,-209,209)
    bridge[:,:,1]=1440+np.clip((p[:,:,1]+1.72)*377,-177,177)
    uv=np.vstack([*parts,bridge])/2815
    k=np.vstack([team.f.ravel(),np.rint(uv.reshape(-1,2).T*1.e6)]).T.astype(int)
    _,idx,inv=np.unique(k,axis=0,return_index=True,return_inverse=True)
    return team.f.ravel()[idx],inv.reshape(-1,3),uv.reshape(-1,2)[idx]

def horse_textures(n,w):
    from melee_actor import actor_pixels
    data=np.load(dest/n/'support.npz')
    out=actor_pixels(w.s,data,0)
    if n==names[0]:
        atlas=out
    else:
        single=geom(source(names[0]))
        ref=single.items['Horse']
        donor=actor_pixels(single,np.load(dest/names[0]/'support.npz'),0,'twin')
        atlas=np.empty((2816,2816,6),np.uint8)
        atlas[:]=[72,56,41,255,194,0]
        atlas[:1792,:1792]=donor
        atlas[:1024,1792:]=out[:1024,:1024]
        y,x=np.mgrid[-200:200,-240:240]
        from melee_actor import neck
        neck_z=x.ravel()/430+1.20
        neck_y=y.ravel()/377-1.72
        atlas[1240:1640,1840:2320,:3]=np.clip(neck(neck_y,neck_z).reshape(400,480,3),0,255)
        atlas[1240:1640,1840:2320,4:]=np.where((neck_z>1.27).reshape(400,480,1),[126,175],[214,0])
        from melee_bones import clone_team
        offsets=clone_team(w,single)
        for side,key in [(1,'Horse.L'),(-1,'Horse.R')]:
            o=w.s.items[key]
            team=restore(o,ref,side)
            ids,f,uv=new_uv(o,team)
            weights=np.vstack([ref.w[team.body.source],o.w[team.head.source]])
            jj=np.vstack([ref.j[team.body.source].astype(int)+offsets[side],o.j[team.head.source].astype(int)+1])
            joints=np.where(weights>0,jj,0).astype('uint16')
            w.t['accessors'][o.prim['attributes']['JOINTS_0']]['componentType']=5123
            w.mesh(key,0,0,team.v,f,uv,joints,ids=ids,q=team.q,old=o,weights=weights)
            # The yoke profile must see the ACTUAL replacement shoulders.
            o.v,o.q=team.v,team.q
    w.image(atlas[:,:,:3],0)
    p=w.t['materials'][0]['pbrMetallicRoughness']
    p.update(metallicRoughnessTexture=dict(index=w.image(atlas[:,:,3:])),metallicFactor=1.,roughnessFactor=1.)

def riders(n,w):
    from melee_actor import actor_pixels
    a=actor_pixels(w.s,np.load(dest/n/'support.npz'),2,'single' if n==names[0] else 'twin')
    props=np.full((2048,2048,3),[255,209,0],np.uint8)
    props[:1792,:1792]=a[:,:,3:]
    p=w.t['materials'][2]['pbrMetallicRoughness']
    p.update(metallicRoughnessTexture=dict(index=w.image(props)),metallicFactor=1.,roughnessFactor=1.)
    return a[:,:,:3]
