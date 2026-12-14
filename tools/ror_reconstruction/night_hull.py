"""CPU-only visual hull and registered comparison of projected surfaces."""
import ctypes as ct
from pathlib import Path
import subprocess

import numpy as np
from scipy import ndimage as ndi

from texture import bake, verify_glb


def native(root):
    cpp = Path(__file__).with_name("night_cpu.cpp")
    dll = root / "night_cpu.dll"
    if not dll.is_file() or dll.stat().st_mtime_ns < cpp.stat().st_mtime_ns:
        tmp = dll.with_suffix(".build.dll")
        subprocess.run(["g++.exe", "-std=c++14", "-shared", "-static", "-O3",
                        str(cpp), "-o", str(tmp)], check=True)
        tmp.replace(dll)
    lib = ct.CDLL(str(dll.resolve()))
    byte = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
    real = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    ids = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    i, f = ct.c_int, ct.c_float
    lib.carve.argtypes = [byte, real, i, i, i, i, f, f, i, byte]
    lib.draw.argtypes = [real, ids, i, real, byte, i, byte, i]
    lib.carve.restype = lib.draw.restype = None
    return lib


def render(lib, xyz, faces, uv, rgb, side):
    out = np.zeros((side, side, 4), np.uint8)
    lib.draw(np.ascontiguousarray(xyz, np.float32), faces, len(faces),
             uv, rgb, len(rgb), out, side)
    return out


# Test opposing and orthogonal views first. Most voxels then fail quickly.
ORDER = [int(f"{k:05b}"[::-1], 2) for k in range(32)]


def carve(lib, o, masks, degrees, step, train=False):
    radius = o.volume_max[0]
    bottom = -max(8, step*4)
    nx = 2*int(np.ceil(radius/step))+1
    nz = int(np.ceil((o.volume_max[2]-bottom)/step))+1
    order = ORDER[:16] if train else ORDER
    cameras = np.array([np.column_stack((o.basis(d, degrees)[:2], np.array(o.anchor)+.5))
                        for d in order], np.float32)
    volume = np.zeros((nz, nx, nx), np.uint8)
    lib.carve(masks[order], cameras, len(order), o.canvas_size, nx, nz, step, bottom,
              1 if train else 2, volume)
    labels, count = ndi.label(volume)
    sizes = np.bincount(labels.ravel())[1:]
    if not count or sizes.max() < 60:
        raise ValueError("No compatible silhouettes. Check registration.")
    keep = np.r_[False, sizes >= max(12, sizes.max()*.001)]
    vol = keep[labels]
    vol[[0, -1]] = False
    return vol, np.array([-(nx//2)*step, -(nx//2)*step, bottom], np.float32)


def surface(vol, offset, step):
    return np.argwhere(vol & ~ndi.binary_erosion(vol))[:, ::-1].astype(np.float32)*step + offset


def calibration(lib, seq, step):
    o = seq.orbit
    scores = {}
    # Use disjoint fitting and scoring views, then rebuild with all 32.
    probes = [seq.masks(p) for p in (0, seq.period//3)]
    for deg in (27, 29, 30, 31, 33):
        values = []
        for masks in probes:
            vol, off = carve(lib, o, masks, deg, step, True)
            pts = surface(vol, off, step)
            for d in ORDER[16:]:
                xy = np.rint(pts @ o.basis(d, deg)[:2].T + o.anchor).astype(int)
                xy = xy.clip(0, o.canvas_size-1)
                src = masks[d] > 127
                test = np.zeros_like(src)
                test[xy[:, 1], xy[:, 0]] = True
                test = ndi.maximum_filter(test, size=max(3, 2*int(step//2)+1))
                values.append(np.count_nonzero(src & test)/max(1, np.count_nonzero(src | test)))
        scores[deg] = float(np.mean(values))
    best = max(scores, key=scores.get)
    return (30 if scores[best]-scores[30] < .005 else best), scores


def reconstruct(lib, seq, folder, tick):
    import trimesh
    from skimage.measure import marching_cubes
    o = seq.orbit
    step = max(1., (o.volume_max[0]*2)/168, o.volume_max[2]/184)
    degrees, scores = calibration(lib, seq, step)
    clouds, quality = [], []
    for p in range(seq.period):
        if p % 5 == 0:
            tick(f"Объём · {p+1}/{seq.period}")
        vol, off = carve(lib, o, seq.masks(p), degrees, step)
        points = surface(vol, off, step)
        clouds.append(points)
        # Prefer separated feet near mid-stride with little change in volume.
        feet = points[points[:, 2] < np.percentile(points[:, 2], 12)]
        spread = np.std(feet[:, 1]) if len(feet) > 10 else 0
        quality.append((vol.sum(), spread))
    size, spread = np.array(quality).T
    value = np.minimum(spread / max(.1, np.median(spread)), 1.05) - 2*abs(size/np.median(size)-1)
    bind = int(value.argmax())
    vol, off = carve(lib, o, seq.masks(bind), degrees, step)
    tick(f"Сетка и текстура · поза {bind+1}")
    field = ndi.gaussian_filter(vol.astype(np.float32), .85)
    v, f, _, _ = marching_cubes(field, .45, allow_degenerate=False)
    mesh = trimesh.Trimesh(v[:, ::-1]*step+off, f, process=True)
    mesh.fix_normals(multibody=True)
    trimesh.smoothing.filter_taubin(mesh, lamb=.45, nu=.48, iterations=6)
    if len(mesh.faces) > 12500:
        mesh = mesh.simplify_quadric_decimation(face_count=12500)
    mesh.process(validate=True)
    refs = folder/"views"
    refs.mkdir(exist_ok=True)
    for d in range(32):
        seq.frame(d, bind).save(refs/f"{d:02}.png")
    bake(o, degrees, refs, mesh.vertices, mesh.faces, 768, folder)
    verify_glb((folder/"model.glb").read_bytes(), len(mesh.faces), 768)
    return clouds, dict(angle=degrees, holdout=scores, voxel_px=step, bind=bind, faces=len(mesh.faces))