"""Self-contained rig modules. Preserve scene axes, texture assignments and clip time."""
from melee_io import *
from rig_gltf import save_glb
from audit_export import validate
from night_worker import VALIDATOR
import copy

MODULES=('team','cart','driver')

def isolate(original,raw,slot):
    t=copy.deepcopy(original)
    def remap(label,entries,owner=None):
        data=t if owner is None else owner
        valid=sorted(set(entries))
        data[label]=[data[label][i] for i in valid]
        return {old:j for j,old in enumerate(valid)}
    sk=t['skins'][slot];t['skins']=[sk]
    nodes=t['nodes']
    active=set(sk['joints'])|{i for i,n in enumerate(nodes) if n.get('skin')==slot}
    parent={c:i for i,n in enumerate(nodes) for c in n.get('children',[])}
    for index in list(active):
        while index in parent:
            index=parent[index]; active.add(index)
    nid=remap('nodes',active)
    mid=remap('meshes',[n['mesh'] for n in t['nodes'] if 'mesh' in n])
    for n in t['nodes']:
        if 'children' in n:n['children']=[nid[c] for c in n['children'] if c in nid]
        if 'mesh' in n:n.update(mesh=mid[n['mesh']],skin=0)
    root,=t['scenes']
    root['nodes']=[nid[i] for i in root['nodes'] if i in nid]
    sk.update(skeleton=nid[sk['skeleton']],joints=[nid[i] for i in sk['joints']])
    clip,=t['animations']
    channels=[c for c in clip['channels'] if c['target']['node'] in nid]
    sid=remap('samplers',[c['sampler'] for c in channels],clip)
    clip['channels']=channels
    for ch in channels:
        ch['target']['node']=nid[ch['target']['node']]
        ch['sampler']=sid[ch['sampler']]
    prim=[m['primitives'][0] for m in t['meshes']]
    materials=remap('materials',[a['material'] for a in prim])
    for a in prim:a['material']=materials[a['material']]
    refs=[a[k] for m in t['materials'] for a in [m['pbrMetallicRoughness']]
          for k in ['baseColorTexture','metallicRoughnessTexture'] if k in a]
    textures=remap('textures',[a['index'] for a in refs])
    for a in refs:a['index']=textures[a['index']]
    images=remap('images',[tx['source'] for tx in t['textures']])
    for tx in t['textures']:tx['source']=images[tx['source']]
    pointers=[(sk,'inverseBindMatrices')]
    for sam in clip['samplers']:pointers.extend([(sam,'input'),(sam,'output')])
    for p in prim:
        pointers.append((p,'indices'))
        for a in [p['attributes'],*p.get('targets',[])]:pointers.extend([(a,k) for k in a])
    ids=remap('accessors',[obj[key] for obj,key in pointers])
    for obj,key in pointers:obj[key]=ids[obj[key]]
    views=t['accessors']+t['images']
    lookup=remap('bufferViews',[a['bufferView'] for a in views])
    for a in views:a['bufferView']=lookup[a['bufferView']]
    binary=bytearray()
    for b in t['bufferViews']:
        start=b.get('byteOffset',0)
        b['byteOffset']=len(binary)
        binary.extend(raw[start:start+b['byteLength']])
        binary.extend(bytes((-len(binary))%4))
    return t,binary

def export(n):
    d=dest/n/'final'
    s=geom(d/'assembly.glb')
    meta=dict(source=sha(d/'assembly.glb'),modules={})
    for i,name in enumerate(MODULES):
        t,binary=isolate(s.t,s.raw,i)
        path=d/(name+'.glb')
        save_glb(t,binary,path)
        report=d/(name+'.json')
        validate(path,VALIDATOR,report)
        errs=json.loads(report.read_text())['issues']
        if errs['numErrors'] or errs['numWarnings']:raise ValueError(path)
        v=geom(path)
        assert np.array_equal(v.tick,s.tick)
        assert set(v.items)=={key for key,actor in s.items.items() if actor.skin==i}
        for key,o in v.items.items():
            ref=s.items[key]
            for field in ('q','v','f','uv','rgb'):
                if not np.array_equal(getattr(o,field),getattr(ref,field)):raise ValueError((n,key,field))
        meta['modules'][name]=dict(sha=sha(path),nodes=list(v.items),keys=45)
    (d/'modules.json').write_text(json.dumps(meta,indent=2))
    print(n,'saved and replayed all modules',flush=True)

def run():
    for n in names:export(n)
