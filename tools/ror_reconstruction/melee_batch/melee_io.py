from pathlib import Path
import numpy as np, json
from PIL import Image,ImageDraw
from refine_source import ROOT,ASSETS,PixelCentre,discover
from rig_gltf import read_glb,read_mesh,accessor,TO_GLTF
from night_review import font,playback
from night_hull import native,render
from night_worker import sha
dest=ROOT/'experiments'/'melee_v1538'
models=ROOT/'experiments'/'textures_v1530'/'review'/'models'
names=('chariot','scythed_chariot')
from io import BytesIO
from types import SimpleNamespace
from rig_gltf import joint_frames
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from functools import lru_cache

def geom(path):
    t,raw=read_glb(path)
    clip,=t['animations']
    channels={(c['target']['node'],c['target']['path']):clip['samplers'][c['sampler']] for c in clip['channels']}
    tick=accessor(t,raw,clip['samplers'][0]['input'])[:,0]
    assert len(tick)==46
    tables=[joint_frames(dict(t,skins=[k]),raw) for k in t['skins']]
    items={}
    images={}
    for ni,obj in enumerate(t['nodes']):
        if 'mesh' not in obj:continue
        mesh=t['meshes'][obj['mesh']]
        title=obj['name']
        a,=mesh['primitives']
        attr=a['attributes']
        v=accessor(t,raw,attr['POSITION'])@TO_GLTF
        f=accessor(t,raw,a['indices']).reshape(-1,3).astype(np.int32)
        uv=accessor(t,raw,attr['TEXCOORD_0']).astype(np.float32)
        j=accessor(t,raw,attr['JOINTS_0'])
        w=accessor(t,raw,attr['WEIGHTS_0'])
        h=obj['skin']
        R,T=tables[h]
        proj=np.repeat(v[None],45,axis=0)
        if a.get('targets'):
            m=accessor(t,raw,channels[ni,'weights']['output']).reshape(46,-1)
            assert np.allclose(m[0],m[-1])
            delta=np.stack([accessor(t,raw,morph['POSITION']) for morph in a['targets']])
            proj+=(m[:-1]@delta.reshape(len(delta),-1)).reshape(45,-1,3)@TO_GLTF
        q=np.zeros_like(proj)
        for k in range(w.shape[1]):
            use=w[:,k]>0
            x=j[use,k]
            q[:,use]+=w[use,k][None,:,None]*((R[:,x]@proj[:,use,:,None])[...,0]+T[:,x])
        slot=a['material']
        if slot not in images:
            tx=t['materials'][slot]['pbrMetallicRoughness']['baseColorTexture']['index']
            view=t['bufferViews'][t['images'][t['textures'][tx]['source']]['bufferView']]
            offset=view.get('byteOffset',0)
            images[slot]=np.asarray(Image.open(BytesIO(raw[offset:offset+view['byteLength']])).convert('RGB')).copy()
        items[title]=SimpleNamespace(v=v,f=f,q=q,uv=uv,slot=slot,rgb=images[slot],j=j,w=w,skin=h,node=ni,prim=a)
    return SimpleNamespace(t=t,raw=raw,tick=tick,items=items,img=images,joint=tables,channels=channels)

def source(n):return models/n/'assembly.glb'

def combine(items,select=None):
    if select is None:select=list(items)
    obj=[items[key] for key in select]
    v=np.vstack([o.v for o in obj])
    q=np.concatenate([o.q for o in obj],axis=1)
    starts=np.cumsum([0]+[len(o.v) for o in obj])
    f=np.vstack([o.f+s for s,o in zip(starts,obj)]).astype(np.int32)
    sides=[len(o.rgb) for o in obj]
    side=max(sides)
    coords={}
    for o in obj:
        if o.slot not in coords:coords[o.slot]=len(coords)
    cols=int(np.ceil(np.sqrt(len(coords))))
    rgb=np.zeros((side*cols,side*cols,3),np.uint8)
    uv=[]
    for o in obj:
        j=coords[o.slot];size=len(o.rgb)
        x,y=j%cols*side,j//cols*side
        rgb[y:y+size,x:x+size]=o.rgb
        uv.append((np.clip(o.uv,0,1)*(size-1)+[x,y])/(len(rgb)-1))
    return q,f,np.vstack(uv).astype(np.float32),rgb,v

def load_views(n):
    return np.load(dest/n/'sprites.npz')

def refs(n,db):
    base=dest/n
    seq=PixelCentre(db[n])
    o=seq.orbit
    basis=np.array([o.basis(d,30) for d in range(32)])
    print(n,seq.period,o.meters_per_pixel,o.canvas_size,o.anchor,flush=True)
    file=np.lib.format.open_memmap(base/'sprites.npy',mode='w+',dtype=np.uint8,shape=(32,45,o.canvas_size,o.canvas_size,4))
    for d in range(32):
        for k in range(45):file[d,k]=np.asarray(seq.frame(d,k))
    del file
    np.savez(base/'sprites.npz',basis=basis,scale=o.meters_per_pixel,anchor=o.anchor)

def ranges(n):
    d=dest/n
    scene=geom(source(n))
    print(n,{i:img.shape for i,img in scene.img.items()})
    for key,o in scene.items.items():
        v=o.v
        _,ids,idx=np.unique(v,axis=0,return_index=True,return_inverse=True)
        tri=idx.reshape(-1)[o.f]
        m=trimesh.Trimesh(v[ids],tri,process=False)
        groups=list(trimesh.graph.connected_components(m.edges_unique,nodes=np.arange(len(ids)),min_len=3))
        print(key,'vert',len(ids),'water',m.is_watertight,'parts',sorted([len(g) for g in groups],reverse=True)[:11],flush=True)
        if key in ['Driver','Painted box','Horse','Horse.R','Horse.L']:
            np.savez(d/(key+'.npz'),v=(o.v@TO_GLTF.T).astype(np.float32),f=o.f)
        if key=='Driver':
            for up in np.arange(2.03,2.61,.045):
                mask=abs(v[:,2]-up)<.023
                if mask.any():print('driver',round(up,3),mask.sum(),v[mask,:2].min(0).round(3),v[mask,:2].max(0).round(3))
    print('done',flush=True)
