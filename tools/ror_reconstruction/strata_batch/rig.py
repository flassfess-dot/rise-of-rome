"""Evaluate the exported skin + morphs and retarget it without changing its rest mesh."""
from copy import deepcopy
from io import BytesIO
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy import sparse
from scipy.spatial.transform import Rotation

from refine_correct_glb import append_array
from rig_gltf import TO_GLTF, accessor, joint_frames, read_glb, save_glb


class Rig:
    def __init__(self, path):
        t, b = read_glb(path)
        self.tree, self.binary = t, b
        clip, = t['animations']
        self.samplers = {(c['target']['node'], c['target']['path']):clip['samplers'][c['sampler']]
                         for c in clip['channels']}
        self.times = accessor(t, b, clip['samplers'][0]['input'])[:, 0]
        self.count = len(self.times)-1
        if self.count < 1 or not np.all(np.diff(self.times) > 0):
            raise ValueError('Bad keyframe times')
        self.keys = {}
        for key, s in self.samplers.items():
            if (s.get('interpolation', 'LINEAR') != 'LINEAR' or
                    not np.array_equal(accessor(t, b, s['input'])[:, 0], self.times)):
                raise ValueError('Incompatible sampler')
            self.keys[key] = accessor(t, b, s['output']).reshape(self.count+1, -1)
        self.tables = [joint_frames(dict(t, skins=[skin]), b) for skin in t['skins']]
        self.parts, images, rest, faces = [], {}, [], []
        size = 0
        for ni, obj in enumerate(t['nodes']):
            if 'mesh' not in obj:
                continue
            primitive, = t['meshes'][obj['mesh']]['primitives']
            a = primitive['attributes']
            v = accessor(t, b, a['POSITION']).astype('f') @ TO_GLTF.astype('f')
            f = accessor(t, b, primitive['indices']).reshape(-1, 3).astype('i')
            j = accessor(t, b, a['JOINTS_0']).astype('i')
            w = accessor(t, b, a['WEIGHTS_0']).astype('f')
            uv = accessor(t, b, a['TEXCOORD_0']).astype('f')
            if not np.allclose(w.sum(1), 1.) or f.min() < 0 or f.max() >= len(v) or not np.isfinite(uv).all():
                raise ValueError('Invalid skin or texture')
            mat = primitive['material']
            if mat not in images:
                tx = t['materials'][mat]['pbrMetallicRoughness']['baseColorTexture']['index']
                view = t['bufferViews'][t['images'][t['textures'][tx]['source']]['bufferView']]
                i = view.get('byteOffset', 0)
                images[mat] = np.asarray(Image.open(BytesIO(b[i:i+view['byteLength']])).convert('RGB'))
            # Weld UV splits within one part only. Keep the original primitive for export.
            _, ids, inv = np.unique(v.round(6), axis=0, return_index=True, return_inverse=True)
            inv = inv.ravel()
            ids = ids.astype('i')
            morphs = primitive.get('targets', [])
            delta = None
            if morphs:
                delta = np.stack([accessor(t, b, m['POSITION']) for m in morphs])
                delta = delta.reshape(len(morphs), -1).astype('f')
            self.parts.append(SimpleNamespace(ni=ni, skin=obj['skin'], v=v, j=j, w=w, uv=uv, f=f, mat=mat,
                                              ids=ids, inv=inv, indices=inv+size, delta=delta))
            rest.append(v[ids])
            faces.append(inv[f]+size)
            size += len(ids)
        if not self.parts or len(self.parts) != len(t['meshes']):
            raise ValueError('Expected a unique mesh on each skinned node')
        self.rest, self.faces = np.vstack(rest), np.vstack(faces).astype('i')
        self.images = images

    def transform(self, p, k):
        rot, offset = self.tables[p.skin]
        r = np.zeros((len(p.v), 3, 3), 'f')
        t = np.zeros_like(p.v)
        for j, w in zip(p.j.T, p.w.T):
            r += w[:, None, None] * rot[k, j]
            t += w[:, None] * offset[k, j]
        return r, t

    def decode(self, k):
        for p in self.parts:
            v = p.v
            if p.delta is not None:
                m = self.keys[p.ni, 'weights'][k]
                v = v + (m @ p.delta).reshape(-1, 3) @ TO_GLTF.astype('f')
            r, t = self.transform(p, k)
            q = (r @ v[:, :, None])[:, :, 0] + t
            if not np.isfinite(q).all():
                raise ValueError('Nonfinite posed vertex')
            yield q

    def poses(self):
        return np.stack([np.vstack([q[p.ids] for p, q in zip(self.parts, self.decode(k))])
                         for k in range(self.count)])

    def render_data(self):
        # Render the unwelded export, with all texture seams and material assignments.
        side = max(max(a.shape[:2]) for a in self.images.values())
        cols = int(np.ceil(np.sqrt(len(self.images))))
        tex = np.zeros((side*cols, side*cols, 3), np.uint8)
        origins = {}
        for i, (mat, im) in enumerate(self.images.items()):
            x, y = i%cols*side, i//cols*side
            tex[y:y+len(im), x:x+im.shape[1]] = im
            origins[mat] = np.array([x, y])
        uv, faces, start = [], [], 0
        for p in self.parts:
            dim = np.array(self.images[p.mat].shape[1::-1])-1
            uv.append((np.clip(p.uv, 0, 1)*dim+origins[p.mat])/(len(tex)-1))
            faces.append(p.f+start)
            start += len(p.v)
        xyz = np.stack([np.vstack(list(self.decode(k))) for k in range(self.count)])
        return xyz, np.ascontiguousarray(np.vstack(faces), 'i'), np.ascontiguousarray(np.vstack(uv), 'f'), tex

    def retarget(self, dest, q, frames, row):
        t = deepcopy(self.tree)
        data = bytearray(self.binary)
        n = len(frames)
        last = 0 if row['mode'] == 'loop' else -1
        clock = np.arange(n+1, dtype='f') * np.float32(row['check_ms']/1000)
        timeline = append_array(t, data, clock, 'SCALAR')
        t['accessors'][timeline].update(min=[0.], max=[float(clock[-1])])
        clip = dict(name=row['id'], channels=[], samplers=[])
        t['animations'] = [clip]

        def channel(node, path, values, kind):
            full = np.concatenate((values, values[[last]]))
            output = append_array(t, data, full.ravel() if kind == 'SCALAR' else full, kind)
            if kind == 'VEC3':
                t['bufferViews'][-1].pop('target', None)
            clip['channels'].append(dict(sampler=len(clip['samplers']), target=dict(node=node, path=path)))
            clip['samplers'].append(dict(input=timeline, output=output, interpolation='LINEAR'))

        # Fit translations of bone clusters to the registered motion, with the original
        # joint rotation tracks as a prior. Only the residual goes to corrective shapes.
        tracks = {key:vals[frames].copy() for key, vals in self.keys.items() if key[1] != 'weights'}
        parents = {child:i for i, node in enumerate(t['nodes']) for child in node.get('children', [])}
        for si, skin in enumerate(t['skins']):
            joints = skin['joints']
            parts = [p for p in self.parts if p.skin == si]
            if not parts:
                raise ValueError('Skin without mesh')
            mat = sparse.vstack([sparse.csr_matrix((p.w.ravel(), (np.repeat(np.arange(len(p.v)), 4),
                                                                p.j.ravel())), shape=(len(p.v), len(joints)))
                                 for p in parts]).tocsr()
            inverse = np.linalg.inv((mat.T @ mat).toarray() + .5*np.eye(len(joints)))
            rot, tr = self.tables[si]
            shifts = []
            for h, k in enumerate(frames):
                offsets = []
                for p in parts:
                    r, a = self.transform(p, k)
                    offsets.append(q[h, p.indices] - ((r @ p.v[..., None])[..., 0]+a))
                shifts.append(inverse @ (mat.T @ np.vstack(offsets)))
            shifts = np.asarray(shifts, 'f')
            world = {}
            for i, node in enumerate(joints):
                parent = parents.get(node)
                local = Rotation.from_quat(tracks[node, 'rotation']).as_matrix()
                delta = shifts[:, i] @ TO_GLTF.T
                if parent in world:
                    delta -= shifts[:, joints.index(parent)] @ TO_GLTF.T
                    delta = (world[parent].transpose(0, 2, 1) @ delta[..., None])[..., 0]
                    local = world[parent] @ local
                world[node] = local
                origin = tracks.get((node, 'translation'), t['nodes'][node]['translation'])
                tracks[node, 'translation'] = origin + delta
            for p in parts:
                mesh = t['meshes'][t['nodes'][p.ni]['mesh']]
                primitive, = mesh['primitives']
                primitive['targets'] = []
                mesh['weights'] = [0.]*n
                mesh.setdefault('extras', {})['targetNames'] = [f'Pose.{j:03}' for j in range(n)]
                base_norm = accessor(self.tree, self.binary, primitive['attributes']['NORMAL'])
                for h, k in enumerate(frames):
                    r, a = self.transform(p, k)
                    a += (p.w[..., None] * shifts[h, p.j]).sum(1)
                    pre = np.linalg.solve(r, (q[h, p.indices]-a)[..., None])[..., 0]
                    delta = (pre-p.v) @ TO_GLTF.T
                    tri = pre[p.f]
                    fn = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
                    norm = np.zeros_like(pre[p.ids])
                    for ix in p.inv[p.f].T:
                        np.add.at(norm, ix, fn)
                    norm /= np.maximum(1e-14, np.linalg.norm(norm, axis=1, keepdims=True))
                    normals = norm[p.inv] @ TO_GLTF.T - base_norm
                    if not np.isfinite(delta).all() or np.max(np.abs(delta)) > 20.:
                        raise ValueError('Unstable corrective shape')
                    primitive['targets'].append(dict(POSITION=append_array(t, data, delta, 'VEC3'),
                                                     NORMAL=append_array(t, data, normals, 'VEC3')))
                channel(p.ni, 'weights', np.eye(n, dtype='f'), 'SCALAR')
        for (ni, key), vals in tracks.items():
            channel(ni, key, vals, 'VEC4' if key == 'rotation' else 'VEC3')
        compact(t, data, dest)


def compact(t, data, dest):
    """Prune the old action and its binary ranges without repacking any image or rest attribute."""
    accessors, views = t['accessors'], t['bufferViews']
    t['accessors'], t['bufferViews'] = [], []
    raw, acc_map, view_map = bytearray(), {}, {}

    def copy_view(obj):
        i = obj['bufferView']
        if i not in view_map:
            view = views[i].copy()
            start = view.get('byteOffset', 0)
            view['byteOffset'] = len(raw)
            raw.extend(data[start:start+view['byteLength']])
            raw.extend(bytes(-len(raw) % 4))
            view_map[i] = len(t['bufferViews'])
            t['bufferViews'].append(view)
        obj['bufferView'] = view_map[i]

    def move(obj, key):
        i = obj[key]
        if i not in acc_map:
            acc = accessors[i].copy()
            copy_view(acc)
            acc_map[i] = len(t['accessors'])
            t['accessors'].append(acc)
        obj[key] = acc_map[i]

    for image in t['images']:
        copy_view(image)
    for skin in t['skins']:
        move(skin, 'inverseBindMatrices')
    for mesh in t['meshes']:
        for p in mesh['primitives']:
            move(p, 'indices')
            for attr in [p['attributes'], *p.get('targets', [])]:
                for key in attr:
                    move(attr, key)
    for s in t['animations'][0]['samplers']:
        move(s, 'input')
        move(s, 'output')
    save_glb(t, raw, dest)
