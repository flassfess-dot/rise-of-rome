"""Fit continuous robe controls on a tetrahedral grid, using four skin slots per vertex."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F

from audit_export import normalize
from priest_rig import NAMES, PARENTS, ramp
from reconstruct_cycle import sha256, write_json
from rig_data import PITCH, QUANTIZATION
from rig_gltf import write_rig


AXES = ([-.198, -.047, .069, .216], [-.303, .205], [.018, .147, .273, .478, .662, .855])


def cage(v):
    axes = tuple(np.array(a) for a in AXES)
    shape = tuple(map(len, axes))
    coords = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    # Freudenthal subdivision shares the same diagonal across neighbouring cells.
    idx = np.array([np.searchsorted(a, x).clip(1, len(a)-1)-1
                    for a, x in zip(axes, v.T)]).T
    t = np.array([((x-a[i])/(a[i+1]-a[i])).clip(0, 1)
                  for x, i, a in zip(v.T, idx.T, axes)]).T
    order = np.argsort(-t, axis=1)
    f = np.take_along_axis(t, order, 1)
    bary = -np.diff(np.c_[np.ones(len(f)), f, np.zeros(len(f))], axis=1)
    nodes = idx[:, None]+np.cumsum(np.eye(3, dtype=int)[order], axis=1)
    ids = np.ravel_multi_index(np.concatenate((idx[:, None], nodes), 1).transpose(2, 0, 1), shape)
    weights = np.zeros((len(v), len(coords)))
    np.put_along_axis(weights, ids, bary, 1)
    cells = []
    for origin in itertools.product(*(range(s-1) for s in shape)):
        for path in itertools.permutations(range(3)):
            verts = np.vstack([origin, origin + np.cumsum(np.eye(3, dtype=int)[list(path)], axis=0)])
            cells.append(np.ravel_multi_index(verts.T, shape))
    return coords, weights, np.asarray(cells)


def fit(cycle, cache, source, output, iterations):
    data = np.load(source/"fit.npz")
    v, inverse, dense, joints, tips, pose, rot = [data[k] for k in
                           ("v","inv","weights","joints","tips","pose","rotations")]
    info = json.loads((source/"fit.json").read_bytes())
    cfg = json.loads((cycle/"cycle-input.json").read_bytes())["preset"]
    x, y, z = v.T
    mask = (x > -.32) & (z < AXES[2][-1])
    points = v[mask]
    controls, weights, cells = cage(points)
    n = len(pose)
    # The first fit supplies the limb timing. Use the surveyed soles to initialise
    # the fabric close to each foot, before fitting the full observed surface.
    left = controls[:, 0] > 0
    foot = np.where(left, 11, 19)
    motion = pose[:, foot]-joints[foot]
    t = (1-ramp((controls[:, 2]-.083)/.80))[None, :, None]
    hip = rot[:, 0]
    start = ((controls-joints[0])[None] @ hip.transpose(0, 2, 1) + pose[:, :1])
    shift = (controls+motion-start)*t
    shift[:, :, 0] *= .41
    shift[:, :, 2] *= .52
    def gpu(a, dtype=torch.float32):
        return torch.as_tensor(np.asarray(a), device="cuda", dtype=dtype)

    init = gpu(start)
    rest = gpu(controls)
    base = gpu(points - weights@controls)
    rot_hip = gpu(hip.transpose(0, 2, 1))
    w = gpu(weights)
    fixed = gpu((controls[:, 2] < .84).astype(float))[None, :, None].repeat(n, 1, 1)
    fixed[10] = 0
    dx = torch.nn.Parameter(gpu(shift))
    optimizer = torch.optim.Adam([dx], lr=.006)
    tet = gpu(cells, torch.long)
    def basis(xs):
        pos = xs[:, tet]
        return pos[:, :, 1:]-pos[:, :, :1]
    inv = torch.linalg.inv(basis(rest[None]))
    floors = gpu(data["target_floor"])
    soles = [gpu((points[:, 2]<.144) & (points[:, 0]*side>.04) &
                 (points[:, 0]*side<.222), torch.bool) for side in (1, -1)]
    grid = gpu(np.load(cache/"fields.npy", mmap_mode="c"))[:, None]*QUANTIZATION
    meters = cfg["meters_per_pixel"]
    origin = gpu(cfg["volume_min"])*meters
    extent = (gpu(grid.shape[2:])-1)*PITCH*meters
    rng = np.random.default_rng(77)
    targets = []
    for i in range(n):
        pv = np.load(cycle/f"aligned/{i:02}.npz")["v"]
        below = pv[(pv[:, 2]<.815) & (pv[:, 0]>-.32)]
        targets.append(below[rng.integers(len(below), size=4500)])
    target = gpu(targets)
    row = torch.arange(n, device="cuda")[:, None]
    def reverse(pair):
        src, dst = pair
        return cKDTree(src).query(dst)[1]
    def accel(a):
        return a.roll(1, 0)+a.roll(-1, 0)-2*a
    def huber(a, beta):
        return F.smooth_l1_loss(a, torch.zeros_like(a), beta=beta)
    # Estimate the deformation of each mesh face. Keep the two tangents
    # independent across tetrahedron boundaries, especially near the ankle.
    triangles = data["faces"]
    triangles = np.searchsorted(np.where(mask)[0], triangles[mask[triangles].all(1)])
    edges = points[triangles[:, 1:]] - points[triangles[:, :1]]
    axes = edges[:, 0] / np.linalg.norm(edges[:, 0], axis=1, keepdims=True)
    other = edges[:, 1] - ((edges[:, 1]*axes).sum(1)[:,None]*axes)
    other /= np.linalg.norm(other, axis=1, keepdims=True)
    frame = gpu(np.stack((axes, other), axis=1))
    edge_pinv = gpu(np.linalg.pinv(edges.transpose(0, 2, 1)))
    inv2 = frame @ edge_pinv.transpose(1, 2)
    tri = gpu(triangles, torch.long)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i in range(iterations+1):
            if i in (iterations//2, 4*iterations//5, 19*iterations//20):
                optimizer.param_groups[0]["lr"] *= .42
            position = init + dx*fixed
            moved = w @ position + base @ rot_hip
            if i%16 == 0:
                matches = np.stack(list(pool.map(reverse, zip(moved.detach().cpu().numpy(), targets))))
                rev = gpu(matches, torch.long)
            reverse_loss = huber((moved[row, rev]-target)*100, 1.)
            query = ((moved-origin)/extent*2-1).flip((-1,)).reshape(n, 1, 1, -1, 3)
            sdf = F.grid_sample(grid, query, padding_mode="border", align_corners=True).reshape(n, -1)
            surface = huber(sdf*100, .75)
            sole = torch.stack([moved[:, m, 2].amin(1) for m in soles], 1)
            contact = huber((sole-floors)*100, .4)
            # Barrier against inside-out cells, with room for shear as the legs cross.
            grad = inv @ basis(position)
            local = grad @ rot_hip.transpose(1, 2)[:, None]
            det = (torch.cross(grad[:, :, 0], grad[:, :, 1], dim=2)*grad[:, :, 2]).sum(2)
            barrier = torch.relu(.46-det).square().mean()
            diag = torch.diagonal(local, dim1=2, dim2=3)
            upright = torch.relu(.54-diag).square().mean()
            strain = (local-torch.eye(3, device="cuda")).square().mean()
            smooth = accel(position*100).square().mean()
            bending = (grad[:, 1:]-grad[:, :-1]).square().mean()
            deformed = moved[:, tri[:, 1:]]-moved[:, tri[:, :1]]
            tangents = inv2 @ deformed
            a, b = tangents.unbind(2)
            norm2 = a.square().sum(-1) + b.square().sum(-1)
            det2 = torch.cross(a, b, dim=2).square().sum(-1)
            small = torch.relu(.15 - det2/norm2.clamp_min(.01)).square().mean()
            excess = torch.relu(norm2-18).mean()
            toe = grad.view(n, 3, 5, 6, 3, 3)[:, [0,2], 0]
            toe_shape = (toe @ toe.transpose(-1,-2) - torch.eye(3, device="cuda")).square().mean()
            loss = (surface + 1.65*reverse_loss + .28*contact + .04*smooth
                    + 55*barrier + 12*upright + .27*strain + .48*bending + .38*toe_shape + 160*small + .14*excess)
            if i%80 == 0 or i == iterations:
                print(i, "mm", round(sdf.detach().abs().mean().item()*1000, 2),
                      "det", round(det.detach().min().item(), 3), "loss", round(loss.item(), 3), flush=True)
            if i == iterations:
                break
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return save(cache, output, info, data, v, inverse, dense, joints, tips, pose, rot, mask,
                controls, weights, position.detach().cpu().numpy(), float(sdf.detach().abs().mean().item()*1000))


def save(cache, output, info, data, v, inverse, dense, joints, tips, pose, rot, mask,
         controls, weights, position, error):
    # Replace the coarse skirt guides with a sparse set of interpolating controls.
    source = cache/"model.glb"
    keep = list(range(21))+[25]
    names = [NAMES[i] for i in keep]
    parents = [PARENTS[i] for i in keep]
    x, y, z = v.T
    arm = (x < -.230) & (y > .008) & (z > 1.07) & (z < 1.42)
    f = ramp((-x-.224)/.291)
    total = dense[arm, 14:16].sum(1)
    dense[arm, 14] = (1-f[arm])*total
    dense[arm, 15] = f[arm]*total
    skin = dense[:, keep]
    skin[mask] = 0
    extras = np.zeros((len(v), len(controls)))
    extras[mask] = weights
    guide = np.flatnonzero((controls[:, 2]<.84) & (extras.max(0)>0))
    skin[:, 0] += extras[:, controls[:, 2]>.84].sum(1)
    skin = np.column_stack((skin, extras[:,guide]))
    for j in guide:
        xx, yy, zz = controls[j]
        side = "L" if xx>0 else "R"
        level = "Thigh" if zz>.45 else "Shin" if zz>.19 else "Toe" if yy<0 else "Foot"
        panel = "Front" if yy<0 else "Back"
        names.append(f"Robe{panel}{j:02}.{side}")
        parents.append(names.index(level+"."+side))
    ids = np.argsort(-skin, axis=1, kind="stable")[:, :4]
    compact = np.take_along_axis(skin, ids, 1)
    assert np.min(compact.sum(1)) > .93
    compact /= compact.sum(axis=1, keepdims=True)
    jnt = np.vstack((joints[keep], controls[guide]))
    tails = np.vstack((tips[keep], controls[guide]+[0.,0.,.047]))
    posed = np.concatenate((pose[:,keep],position[:,guide]),1)
    rotations = np.concatenate((rot[:,keep],np.repeat(rot[:, :1],len(guide),axis=1)),1)
    local = rotations.copy()
    local[:, 1:] = rotations[:, parents[1:]].transpose(0, 1, 3, 2) @ rotations[:, 1:]
    relative = posed.copy()
    relative[:, 1:] = np.einsum("fjba,fjb->fja", rotations[:,parents[1:]],
                                     posed[:, 1:]-posed[:,parents[1:]])
    output.mkdir(exist_ok=True, parents=True)
    binary = output/"priest-rig.glb"
    with TemporaryDirectory(dir=output) as temp:
        raw_glb = Path(temp)/"animated.glb"
        write_rig(source, raw_glb, names, parents, jnt, tails, ids[inverse], compact[inverse],
                  local, posed[:, 0], info["frame_ms"], label="Priest", translations=relative)
        normalize(raw_glb, binary)
    np.savez(output/"fit.npz", v=v, inv=inverse, faces=data["faces"], weights=skin, joints=jnt,
             tips=tails, pose=posed, rotations=rotations, target_floor=data["target_floor"])
    info.update(model_sha256=sha256(binary), bones=names, lower_surface_error_mm=error)
    write_json(output/"fit.json", info)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cycle", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--iterations", type=int, default=400)
    args = cli.parse_args()
    fit(args.cycle, args.cache, args.source, args.output, args.iterations)
