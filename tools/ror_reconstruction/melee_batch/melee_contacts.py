from melee_io import *
from refine_contact import detect
from refine_contours import Kernels,gpu
import torch

def straddle(a,b):
    n=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0])
    d=np.einsum("ijk,ik->ij",b-a[:,:1],n)
    eps=1.e-6*np.linalg.norm(n,axis=1)
    return (d.min(1)<-eps)&(d.max(1)>eps)

def hits(model,q,faces,samples=1):
    f=gpu(faces,torch.int32)
    pos=gpu(q/.011)
    real=[]
    for i in range(samples):
        x=pos.lerp(pos.roll(-1,0),i/samples) if i else pos
        hit=detect(model,x.contiguous(),f)
        if len(hit):
            triangles=x[hit[:,0,None,None],f[hit[:,1:]].long()].cpu().numpy()*.011
            a,b=triangles.transpose(1,0,2,3)
            hit=hit[gpu(straddle(a,b)&straddle(b,a),torch.bool)]
            hit[:,0]=hit[:,0]*samples+i
            real.append(hit.cpu().numpy())
    return np.vstack(real) if real else np.empty((0,3),int)



def sweep(k,q,f,jump=10):
    res=[]
    for i in range(0,len(q),jump):
        h=hits(k,q[i:i+jump],f,1)
        if len(h):
            h[:,0]+=i
            res.append(h)
    return np.vstack(res) if res else np.empty((0,3),int)

def show(h,v,f,labels):
    if not len(h):print('clear',flush=True);return
    keys=np.sort(np.array(labels)[f[h[:,1:],0]],axis=1)
    for pair in np.unique(keys,axis=0):
        m=(keys==pair).all(1)
        a=h[m,1]
        x=v[f[a]].mean(1)
        print(*pair,m.sum(),len(np.unique(h[m,0])),x.min(0).round(3),x.max(0).round(3),flush=True)


def audit(k,n,tag='final'):
    from refine_melee_rigid import motion_report
    d=dest/n/tag
    info=json.loads((d/'report.json').read_text())
    path=source(n) if tag=='original' else d/'assembly.glb'
    assert sha(path)==info['hash']
    m=np.load(d/'mesh.npz')
    q=np.load(d/'motion.npy',mmap_mode='r')
    v,f=m['v'],m['f']
    lbl=np.zeros(len(v),dtype='<U32')
    rigid={}
    for key,p in info['meshes'].items():
        sl=slice(p['i'],p['j']);lbl[sl]=key
        if key.startswith(('Wheel','Scythe','Wooden','Hubs','Shafts','Drawbar','Painted box','Spear')):
            rigid[key]=motion_report(v[sl],q[:,sl])
        topo=p['topology']
        if topo['boundary_edges'] or topo['edges_over_two_faces'] or topo['rest_area_under_1e-12_m2']:
            print('topology',key,topo)
    print(n,tag,'rigid max [mm]',{k:round(p['max_error']*1.e3,4) for k,p in rigid.items()},flush=True)
    h=sweep(k,q,f)
    np.save(d/'collisions.npy',h)
    show(h,v,f,lbl)
    out=dict(sha=info['hash'],samples=len(q),intersections=len(h),rigidity=rigid,crossed_samples=np.unique(h[:,0]).tolist())
    if 'Spear' in info['meshes']:
        p=info['meshes']['Spear']
        a=info['meshes']['Driver']
        # Vertex sampling complements the triangle crossing checks.
        tip=q[:,p['i']:p['j']]
        grip=q[:,a['i']:a['j']]
        gaps=np.array([cKDTree(h).query(t)[0].min() for h,t in zip(grip,tip)])
        out['grip_vertex_gap_m']=[float(gaps.min()),float(gaps.max())]
    (d/'audit.json').write_text(json.dumps(out,indent=2))
    print('done',n,len(h),flush=True)

def both(stage='final'):
    k=Kernels()
    for n in names:audit(k,n,stage)
