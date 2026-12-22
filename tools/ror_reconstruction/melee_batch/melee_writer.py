"""Amend an assembled multi-skin GLB without changing its clocks or source armatures."""
from melee_io import *
from rig_gltf import save_glb,TYPES
from audit_export import validate
from night_worker import VALIDATOR
import copy

def normals(v,f):
    a,b,c=v[f].transpose(1,0,2)
    fn=np.cross(b-a,c-a)
    out=np.zeros_like(v,dtype=float)
    for corner in f.T:np.add.at(out,corner,fn)
    return out/np.maximum(np.linalg.norm(out,axis=1,keepdims=True),1.e-20)

class Writer:
    def __init__(self,s):
        self.s=s
        self.t=copy.deepcopy(s.t)
        self.clip,=self.t['animations']
        self.changed={}
        self.time=self.clip['samplers'][0]['input']
        self.table=s.joint.copy()
        self.t['asset']['generator']='RoR | melee chariots | v1538'

    def put(self,index,array):
        acc=self.t['accessors'][index]
        data=np.ascontiguousarray(array,dtype=TYPES[acc['componentType']]).reshape(len(array),-1)
        if not np.isfinite(data).all():raise ValueError(index)
        acc['count']=len(data)
        if 'min' in acc:acc.update(min=data.min(0).tolist(),max=data.max(0).tolist())
        self.changed[acc['bufferView']]=data.tobytes()
        return index

    def view(self,data=None,target=None):
        k=len(self.t['bufferViews'])
        item={'buffer':0}
        if target:item.update(target=target)
        self.t['bufferViews'].append(item)
        if data is not None:self.changed[k]=data
        return k

    def add(self,array,kind='VEC3',component=5126,target=None,limit=False):
        k=len(self.t['accessors'])
        a=dict(bufferView=self.view(target=target),type=kind,componentType=component)
        if limit:a.update(min=[],max=[])
        self.t['accessors'].append(a)
        return self.put(k,array)

    def channel(self,node,key,x,kind):
        values=np.concatenate((x,x[:1]))
        if key=='rotation':
            for k in range(1,len(values)):
                if np.dot(values[k-1],values[k])<0:values[k]*=-1
        acc=self.add(values.ravel() if kind=='SCALAR' else values,kind)
        clip=self.clip
        clip['channels'].append(dict(sampler=len(clip['samplers']),target=dict(node=node,path=key)))
        clip['samplers'].append(dict(input=self.time,output=acc,interpolation='LINEAR'))

    def bone(self,h,name,pivot,rot,centre):
        sk=self.t['skins'][h]
        R,T=self.table[h]
        i=sk['inverseBindMatrices']
        inverse=accessor(self.t,self.s.raw,i).reshape(-1,4,4).transpose(0,2,1)
        root=np.linalg.inv(inverse[0])
        assert len(inverse)==len(sk['joints']) and np.allclose(root[:3,:3],np.eye(3))
        bind=root[:3,3]@TO_GLTF
        parent=sk['joints'][0]
        origin=R[:,0]@bind+T[:,0]
        node=len(self.t['nodes'])
        self.t['nodes'][parent].setdefault('children',[]).append(node)
        self.t['nodes'].append(dict(name=name,rotation=[0.,0.,0.,1.],translation=((pivot-bind)@TO_GLTF.T).tolist()))
        j=len(sk['joints'])
        sk['joints'].append(node)
        rel=R[:,0].transpose(0,2,1)
        self.channel(node,'translation',np.einsum('fij,fj->fi',rel,centre-origin)@TO_GLTF.T,'VEC3')
        self.channel(node,'rotation',Rotation.from_matrix(TO_GLTF@rel@rot@TO_GLTF.T).as_quat(),'VEC4')
        extra=np.eye(4)
        extra[:3,3]=-TO_GLTF@pivot
        self.put(i,np.concatenate([inverse,extra[None]]).transpose(0,2,1))
        self.table[h]=(np.concatenate([R,rot[:,None]],axis=1),np.concatenate([T,(centre-rot@pivot)[:,None]],axis=1))
        return j

    def image(self,rgb,index=None):
        out=BytesIO()
        Image.fromarray(rgb).save(out,format='PNG',compress_level=3)
        if index is None:
            index=len(self.t['images'])
            self.t['images'].append(dict(mimeType='image/png',bufferView=self.view()))
            tex=len(self.t['textures'])
            self.t['textures'].append(dict(source=index,sampler=0))
        else:tex=None
        self.changed[self.t['images'][index]['bufferView']]=out.getvalue()
        return tex

    def material(self,name,rgb,metal=None):
        a=dict(baseColorTexture=dict(index=self.image(rgb)),metallicFactor=.0,roughnessFactor=.77)
        if metal is not None:a.update(metallicRoughnessTexture=dict(index=self.image(metal)),roughnessFactor=1.,metallicFactor=1.)
        k=len(self.t['materials'])
        self.t['materials'].append(dict(name=name,pbrMetallicRoughness=a,doubleSided=False))
        return k

    def mesh(self,name,skin,slot,v,f,uv,joint,*,ids=None,q=None,old=None,weights=None):
        # UV seam copies use a common set of geometric normals and pre-skin correctives.
        t=self.t
        if ids is None:ids=np.arange(len(v))
        welded=ids[f]
        nw=normals(v,welded)
        if weights is None:
            weights=np.zeros((len(v),4));weights[:,0]=1
            j=np.zeros_like(weights,dtype='uint16');j[:,0]=joint
        else:j=joint
        if old is not None:
            node=old.node
            mesh=t['meshes'][t['nodes'][node]['mesh']]
            prim=mesh['primitives'][0]
            attr=prim['attributes']
            if f.max()>=65536:t['accessors'][prim['indices']]['componentType']=5125
            self.put(prim['indices'],f.ravel())
            for key,arr in [('POSITION',v[ids]@TO_GLTF.T),('NORMAL',nw[ids]@TO_GLTF.T),('TEXCOORD_0',uv),
                            ('JOINTS_0',j[ids]),('WEIGHTS_0',weights[ids])]:self.put(attr[key],arr)
            if 'TEXCOORD_1' in attr:self.put(attr['TEXCOORD_1'],uv)
        else:
            attr=dict(POSITION=self.add(v[ids]@TO_GLTF.T,target=34962,limit=True),
                NORMAL=self.add(nw[ids]@TO_GLTF.T,target=34962),TEXCOORD_0=self.add(uv,'VEC2',target=34962),
                JOINTS_0=self.add(j[ids],'VEC4',5123,34962),WEIGHTS_0=self.add(weights[ids],'VEC4',5126,34962))
            if slot==1:attr['TEXCOORD_1']=attr['TEXCOORD_0']
            prim=dict(attributes=attr,material=slot,indices=self.add(f.ravel(),'SCALAR',5125,34963))
            mesh=dict(name=name,primitives=[prim])
            node=len(t['nodes'])
            t['scenes'][t.get('scene',0)]['nodes'].append(node)
            t['nodes'].append(dict(name=name,mesh=len(t['meshes']),skin=skin))
            t['meshes'].append(mesh)
        if q is None:
            assert not prim.get('targets')
            return
        R,T=self.table[skin]
        values=np.eye(len(q))
        if old is not None:
            chan=self.s.channels[node,'weights']
            self.put(chan['output'],np.vstack([values,values[:1]]).ravel())
        else:self.channel(node,'weights',values,'SCALAR')
        mesh['weights']=[0.]*len(q)
        mesh.setdefault('extras',{})['targetNames']=[f'Pose.{k:02}' for k in range(len(q))]
        targets=prim.setdefault('targets',[])
        for k,pos in enumerate(q):
            r=(R[k,j]*weights[:,:,None,None]).sum(1)
            off=(T[k,j]*weights[:,:,None]).sum(1)
            pre=np.linalg.solve(r,(pos-off)[...,None])[...,0]
            delta=pre-v
            delta[np.linalg.norm(delta,axis=1)<1.e-7]=0
            dn=normals(pre,welded)-nw
            if len(targets)<=k:targets.append({})
            for prop,arr in [('POSITION',delta),('NORMAL',dn)]:
                dat=arr[ids]@TO_GLTF.T
                if prop in targets[k]:self.put(targets[k][prop],dat)
                else:targets[k][prop]=self.add(dat,target=34962,limit=(prop=='POSITION'))

    def finish(self,d):
        d.mkdir(exist_ok=True,parents=True)
        binary=bytearray()
        for i,view in enumerate(self.t['bufferViews']):
            if i in self.changed:buf=self.changed[i]
            else:
                start=view.get('byteOffset',0)
                buf=self.s.raw[start:start+view['byteLength']]
            view.update(byteOffset=len(binary),byteLength=len(buf))
            binary.extend(buf)
            binary.extend(bytes((-len(binary))%4))
        path=d/'assembly.glb'
        save_glb(self.t,binary,path)
        validate(path,VALIDATOR,d/'validation.json')
        return path
