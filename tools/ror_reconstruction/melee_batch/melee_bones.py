from melee_io import *
import copy

def clone_team(w,single):
    """Import the two body rigs in parallel under a stationary parent.
    Keep the scythed head channels intact and share the driver's original clock.
    """
    t=w.t;nodes=t['nodes']
    sk=t['skins'][0];src=single.t['skins'][0]
    assert np.allclose(single.tick,w.s.tick)
    root=len(nodes)
    orig=sk['skeleton']
    assert nodes[0]['children']==[orig]
    nodes[0]['children']=[root]
    nodes.append(dict(name='Team',translation=[0.,0.,0.],rotation=[0.,0.,0.,1.],children=[orig]))
    sk['joints'].insert(0,root);sk['skeleton']=root
    w.channel(root,'rotation',np.tile([0.,0.,0.,1.],(45,1)),'VEC4')
    def inverse(s):
        return accessor(s.t,s.raw,s.t['skins'][0]['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
    inv=[np.eye(4)[None],inverse(w.s)]
    R,T=w.table[0]
    rs=[np.tile(np.eye(3),(45,1,1,1)),R]
    ts=[np.zeros((45,1,3)),T]
    offsets={}
    for side,suffix in [(1,'.L'),(-1,'.R')]:
        shift=np.array([.524*side,0.,0.])
        offsets[side]=len(sk['joints'])
        mapping={j:len(nodes)+i for i,j in enumerate(src['joints'])}
        nodes[root]['children'].append(mapping[src['skeleton']])
        for j in src['joints']:
            a=copy.deepcopy(single.t['nodes'][j])
            a['name']='Team'+suffix+'.'+a['name']
            if 'children' in a:a['children']=[mapping[node] for node in a['children']]
            parent=j==src['skeleton']
            if parent:a['translation']=(np.array(a['translation'])+shift@TO_GLTF.T).tolist()
            for prop,kind in [('translation','VEC3'),('rotation','VEC4')]:
                if (j,prop) not in single.channels:continue
                k=single.channels[j,prop]['output']
                values=accessor(single.t,single.raw,k)[:-1].copy()
                if parent and prop=='translation':values+=shift@TO_GLTF.T
                w.channel(mapping[j],prop,values,kind)
            sk['joints'].append(mapping[j]);nodes.append(a)
        mat=np.eye(4);mat[:3,3]=-shift@TO_GLTF.T
        inv.append(inverse(single)@mat)
        R0,T0=single.joint[0]
        rs.append(R0);ts.append(T0+shift-R0@shift)
    w.put(sk['inverseBindMatrices'],np.concatenate(inv).transpose(0,2,1))
    w.table[0]=(np.concatenate(rs,axis=1),np.concatenate(ts,axis=1))
    return offsets
