"""Geometry targets for equipment that becomes detached in the last pose.

A target has its own topology. It is not a candidate or a substitute for the skinned GLB.
"""
from pathlib import Path
import tempfile
import json

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from night_hull import native, render, ORDER
from night_worker import sha
from refine_source import ROOT
from rig_gltf import read_mesh
from strata_batch.links import aligned_masks, companion
from strata_batch.pose_priors import match_tail
from strata_batch.sources import References, OUT, read


def volume(ref, masks, step):
    o = ref.orbit
    radius = o.volume_max[0]
    bottom = -max(10., 5*step)
    nx = 2*int(np.ceil(radius/step))+3
    nz = int(np.ceil((o.volume_max[2]-bottom)/step))+3
    cameras = np.array([np.column_stack((o.basis(d, ref.angle)[:2], np.array(o.anchor)+.5))
                        for d in ORDER], np.float32)
    vol = np.zeros((nz, nx, nx), np.uint8)
    native(ROOT).carve(np.ascontiguousarray(masks[ORDER], np.uint8), cameras, 32, o.canvas_size,
                       nx, nz, step, bottom, 3, vol)
    vol[[0,-1]] = 0
    vol[:,[0,-1]] = 0
    vol[:,:,[0,-1]] = 0
    labels, count = ndi.label(vol, structure=np.ones((3,3,3)))
    if count == 0:
        raise ValueError('No common surface for terminal pose')
    keep = np.bincount(labels.ravel()) >= max(7, int(8/step**3))
    keep[0] = False
    return keep[labels], np.array([-(nx//2)*step, -(nx//2)*step, bottom], np.float32)


def terminal_surface(ref, masks):
    from skimage.measure import marching_cubes
    import trimesh
    o = ref.orbit
    step = max(.86, o.volume_max[0]*2/440, o.volume_max[2]/260)
    # A one-pixel shell prevents losing tilted shields and sub-voxel shafts.
    # It is used only for seeding. Optimize and score against undilated x4 frames.
    vol, origin = volume(ref, ndi.maximum_filter(masks, size=(1,3,3)), step)
    field = ndi.gaussian_filter(vol.astype(np.float32), .62)
    v, f, _, _ = marching_cubes(field, .45, allow_degenerate=False)
    mesh = trimesh.Trimesh(v[:, ::-1]*step+origin, f, process=True)
    mesh.fix_normals(multibody=True)
    trimesh.smoothing.filter_taubin(mesh, lamb=.45, nu=.48, iterations=4)
    if len(mesh.faces)>32000:
        smaller = mesh.simplify_quadric_decimation(face_count=32000)
        smaller.process(validate=True)
        if smaller.is_watertight:
            mesh = smaller
    from strata_batch.fit import optimize, Profile
    from types import SimpleNamespace
    proxy = SimpleNamespace(rest=mesh.vertices, faces=mesh.faces)
    start = np.asarray(mesh.vertices, dtype='f')[None]
    cfg = Profile('terminal sculpt', 4., 210, 3.4, .45)
    if mesh.is_watertight:
        refined = optimize(proxy, ref, start, 'precision', dict(mode='static'),
                           lambda msg: print('reference', msg, flush=True), start, cfg, .35)
        mesh.vertices = refined[0]
    return mesh


def review(path, ref, out):
    v, _, f, uv, rgb = read_mesh(path)
    lib, o = native(ROOT), ref.orbit
    size = o.canvas_size
    images, scores = [], []
    for d in range(32):
        p = v @ o.basis(d, ref.angle).T/o.meters_per_pixel
        p[:, :2] += o.anchor
        img = render(lib, p, f, np.ascontiguousarray(uv), np.ascontiguousarray(rgb), size)
        a = np.asarray(ref.frame(d, 0).getchannel('A'))>127
        b = img[:, :, 3]>127
        scores.append(float(np.count_nonzero(a & b)/np.count_nonzero(a | b)))
        images.append(Image.fromarray(img))
    panel = Image.new('RGB', (size*4, size*2+24), '#1b2028')
    brush = ImageDraw.Draw(panel)
    for i, d in enumerate([0,8,16,int(np.argmin(scores))]):
        for j, im in enumerate([ref.frame(d,0), images[d]]):
            panel.paste(im, (i*size, 24+j*size), im)
        brush.text((i*size+4, 5), f'D{d:02}  {scores[d]*100:.3f}%')
    panel.save(out/'views.png')
    return scores


def build(row, ref):
    from texture import bake
    out = OUT/'targets'/row['id']
    out.mkdir(exist_ok=True, parents=True)
    mesh_path = out/'surface.glb'
    manifest = out/'reference.json'
    parent = companion(row, read(OUT/'inventory.json'), 'death')
    if not parent or row['action']!='decay':
        raise ValueError('No corresponding death sheet')
    if manifest.exists() and mesh_path.exists():
        m = read(manifest)
        if (m.get('edition') == 3 and m['source']==row['sha256'] and m['death']==parent['sha256']
                and m['surface_sha']==sha(mesh_path)):
            return mesh_path
    death = References(parent)
    comparison = match_tail(*aligned_masks(death, death.period-1, ref, 0))
    use_last = comparison['reusable']
    masks = ref.masks(0)
    if use_last:
        ox, oy = [int(x+.5) for x in ref.orbit.anchor]
        s = ref.orbit.canvas_size
        last = np.stack([np.asarray(death.base.crop(d, death.period-1, (-ox,-oy),(s,s)).getchannel('A'))
                         for d in range(32)])
        masks = np.maximum(masks, last)
    mesh = terminal_surface(ref, masks)
    with tempfile.TemporaryDirectory(dir=out) as name:
        tmp = Path(name)
        for d in range(32):
            ref.frame(d, 0).save(tmp/f'{d:02}.png')
        bake(ref.orbit, ref.angle, tmp, mesh.vertices, mesh.faces, 1024, tmp)
        (tmp/'model.glb').replace(mesh_path)
    scores = review(mesh_path, ref, out)
    meta = dict(edition=3, kind='unrigged reference only', source=row['sha256'], death=parent['sha256'],
                use_last=use_last, comparison=comparison, views=scores, mean=float(np.mean(scores)),
                minimum=min(scores), surface_sha=sha(mesh_path))
    manifest.write_text(json.dumps(meta, indent=2))
    return mesh_path
