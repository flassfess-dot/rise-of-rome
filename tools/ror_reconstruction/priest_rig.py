"""Fit one continuous, skinned priest and a rigid crook to a registered walk."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from audit_export import normalize
from orbit import Orbit
from reconstruct_cycle import sha256, write_json
from rig_data import PITCH, QUANTIZATION
from rig_fit import exp_rotation, transforms
from rig_gltf import read_mesh, write_rig
from rig_villager import NAMES as BODY, PARENTS as TREE

NAMES = BODY + ["Crook", "HemFront", "HemBack"]
PARENTS = list(TREE) + [16, 0, 0]
IDX = {name: j for j, name in enumerate(NAMES)}


def ramp(x):
    t = x.clip(0, 1)
    return t*t*(3-2*t)


def bind_pose():
    # Landmarks in the registered, Z-up phase 10. The arm holding the crook
    # extends to the viewer's left. The loose sleeve is on the other arm.
    joints = np.array([
        [0, -.01, .89], [0, -.025, 1.02], [0, -.04, 1.2], [0, -.085, 1.44], [0, -.12, 1.515],
        [.04, -.04, 1.39], [.213, -.09, 1.35], [.334, -.19, 1.14], [.193, -.335, 1.13],
        [.11, .0, .875], [.125, -.07, .48], [.131, .04, .088], [.13, -.09, .051],
        [-.04, -.038, 1.39], [-.218, .025, 1.357], [-.375, .157, 1.217], [-.46, .051, 1.208],
        [-.10, .0, .875], [-.107, -.20, .50], [-.10, .025, .142], [-.10, -.084, .103],
        [.093, -.08, .83], [.093, .07, .83], [-.093, -.08, .83], [-.093, .07, .83],
        [-.46, -.044, 1.218], [0, -.134, .86], [0, .11, .86]
    ])
    tail = joints.copy()
    for i, parent in enumerate(PARENTS):
        if parent >= 0 and np.array_equal(tail[parent], joints[parent]):
            tail[parent] = joints[i]
    tail[4] = [.01, -.146, 1.717]
    tail[8] = [.079, -.365, 1.139]
    tail[12] = [.13, -.147, .04]
    tail[20] = [-.10, -.13, .087]
    tail[21:] = [[.14,-.2,.23], [.13,.14,.23], [-.12,-.2,.23], [-.13,.14,.23],
                 [-.46,-.31,.026], [0,-.232,.22], [0,.16,.22]]
    return joints, tail


def bind_weights(v):
    x, y, z = v.T
    weights = np.zeros((len(v), len(NAMES)))
    # Smooth bands across torso, shoulders and hood.
    weights[:, 0] = 1
    def add(i, a):
        weights[:] *= (1-a)[:, None]
        weights[:, i] += a
    add(1, ramp((z-.84)/.24))
    add(2, ramp((z-1.045)/.22))
    add(3, ramp((z-1.32)/.21))
    add(4, ramp((z-1.427)/.117))
    add(5, ramp((x-.078)/.15)*ramp((z-1.19)/.2)*(1-ramp((z-1.42)/.121)))
    add(6, ramp((x-.157)/.128)*ramp((z-.91)/.19)*(1-ramp((z-1.408)/.11)))
    sleeve = ramp((x-.143)/.135)*ramp((z-.866)/.14)*(1-ramp((z-1.11)/.17))
    cuff = ramp((-y-.197)/.11)*ramp((z-.845)/.13)*(1-ramp((z-1.2)/.115))*ramp((x+.07)/.16)
    add(7, np.maximum(sleeve, cuff))
    add(8, cuff*(1-ramp((x-.093)/.112)))
    add(13, ramp((-x-.065)/.17)*ramp((z-1.13)/.16))
    add(14, ramp((-x-.174)/.15)*ramp((z-1.04)/.12))
    add(15, ramp((-x-.311)/.134))
    add(16, ramp((-x-.394)/.048)*(1-ramp((y-.045)/.107)))
    crook = np.maximum.reduce([ramp((1.17-z)/.055), ramp((z-1.257)/.064),
                               1-ramp((y+.015)/.08)])
    add(25, ramp((-x-.333)/.084)*crook)
    # Interpolate the hem around the feet. The centre panels can expand in depth
    # when the feet pass one another without pulling the entire robe sideways.
    lower = (z < .93) & (x > -.32)
    left = ramp((x+.088)/.195)
    front = ramp((-y+.086)/.243)
    ankle = 1-ramp((z-.092)/.125)
    mid = (1-ramp((abs(x-.004)-.006)/.075))*ramp((z-.105)/.076)
    robe = ramp((z-.094)/.158)*(1-ramp((z-.495)/.353))
    for side, leg, panel in ((left, 9, 21), (1-left, 17, 23)):
        a = side * lower * (1-ramp((z-.69)/.233))
        shin = 1-ramp((z-.32)/.36)
        toe = ramp((-y-.051)/.082)
        w = np.zeros_like(weights)
        w[:, leg+2] = ankle*(1-toe)
        w[:, leg+3] = ankle*toe
        w[:, leg] = (1-ankle)*(1-robe)*(1-shin)
        w[:, leg+1] = (1-ankle)*(1-robe)*shin
        for direction, k in ((front, 0), (1-front, 1)):
            w[:, panel+k] = (1-ankle)*robe*(1-mid)*direction
            w[:, 26+k] = (1-ankle)*robe*mid*direction
        if leg == 9:
            garment = w*a[:, None]
        else:
            garment += w*a[:, None]
    weights = garment + weights*(1-garment.sum(1, keepdims=True))
    ids = np.argsort(-weights, axis=1, kind="stable")[:, :4]
    compact = np.take_along_axis(weights, ids, 1).clip(0, 1)
    compact[compact < .00001] = 0
    compact /= compact.sum(axis=1, keepdims=True)
    ids[compact == 0] = 0
    return ids, compact


def center(points):
    return (np.quantile(points, .02, axis=0)+np.quantile(points, .98, axis=0))*.5


def tracks(points):
    x, y, z = points.T
    pole = points[(x < -.337) & (z < .96)]
    bottom = pole[pole[:, 2] < pole[:, 2].min()+.055]
    crown = points[(x < -.312) & (z > 1.42)]
    top = crown[crown[:, 2] > crown[:, 2].max()-.085]
    staff = np.array([center(bottom), center(pole[pole[:, 2] > .84]), center(top)])
    head = center(points[(z > 1.55) & (abs(x) < .184)])
    hips = center(points[(abs(z-.815)<.035) & (abs(x)<.30)])
    feet = []
    for sign in (1, -1):
        limb = points[(sign*x>.044) & (sign*x<.183) & (z<.135)]
        low = limb[:, 2].min()
        toes = limb[limb[:, 2]<low+.054]
        feet.append([np.median(toes[:, 0]), .62*center(toes)[1]+.38*center(limb)[1], low])
    return hips, head, staff, feet


def motion_guess(observed, joints, bind):
    hips, head, staff, feet = observed
    n = len(hips)
    loc = np.tile(joints, (n, 1, 1))
    rot = np.tile(np.eye(3), (n, len(joints), 1, 1))
    loc[:, :3] += (hips-hips[bind])[:, None]*[.63, .36, 0] + (head-head[bind])[:, None]*[0, 0, .73]
    loc[:, 3:5] += (head-head[bind])[:, None]
    for i in range(n):
        ref = staff[bind]
        R = Rotation.align_vectors(staff[i]-staff[i].mean(0), ref-ref.mean(0))[0].as_matrix()
        loc[i, [16, 25]] = (joints[[16, 25]]-ref.mean(0))@R.T+staff[i].mean(0)
        rot[i, [16, 25]] = R
    loc[:, 15] += .55*(loc[:, 16]-joints[16])
    for s, leg, panel in ((0, 9, 21), (1, 17, 23)):
        diff = feet[:, s] - feet[bind, s]
        diff[:, 0] *= .35
        loc[:, leg+2:leg+4] += diff[:, None]
        loc[:, leg+1] += diff*[.7, .5, .47]
        theta = np.arctan2(diff[:, 1], .797)
        rot[:, leg] = Rotation.from_euler("x", theta*.75).as_matrix()
        rot[:, leg+1] = Rotation.from_euler("x", theta).as_matrix()
        rot[:, panel:panel+2] = Rotation.from_euler("x", theta*.87).as_matrix()[:, None]
    return loc, rot


def fit(cycle, cache, output, iterations):
    info = json.loads((cycle/"aligned/cycle.json").read_bytes())
    identity = json.loads((cache/"identity.json").read_bytes())
    if identity["source"] != sha256(cycle/"aligned/cycle.json") or identity["bind"] != 10:
        raise ValueError("The observations are for a different walk or bind pose")
    cfg = json.loads((cycle/"cycle-input.json").read_bytes())
    orbit = Orbit(**cfg["preset"])
    n, bind = info["frames"], identity["bind"]
    source = cache/"model.glb"
    raw, _, faces, _, _ = read_mesh(source)
    v, inv = np.unique(raw, axis=0, return_inverse=True)
    ids, w = bind_weights(v)
    dense = np.zeros((len(v), len(NAMES)))
    np.add.at(dense, (np.arange(len(v))[:, None], ids), w)
    joints, tips = bind_pose()
    features = (dense[:, :, None]*np.c_[v, np.ones(len(v))][:, None]).reshape(len(v), -1)
    target = []
    rng = np.random.default_rng(515)
    for i in range(n):
        file = cycle/f"aligned/{i:02}.npz"
        if sha256(file) != info["surfaces"][i]["sha256"]:
            raise ValueError(f"Stale pose {i}")
        points = np.load(file)["v"]
        target.append(points[rng.integers(len(points), size=6000)])
    observations = list(zip(*(tracks(np.load(cycle/f"aligned/{i:02}.npz")["v"]) for i in range(n))))
    observed = [gaussian_filter1d(np.asarray(x), .6, axis=0, mode="wrap") for x in observations]
    loc, rot = motion_guess(observed, joints, bind)

    def gpu(data):
        return torch.as_tensor(np.asarray(data), device="cuda", dtype=torch.float32)

    grid = gpu(np.load(cache/"fields.npy", mmap_mode="c"))[:, None]*QUANTIZATION
    origin = gpu(orbit.volume_min)*orbit.meters_per_pixel
    extent = (gpu(grid.shape[2:])-1)*PITCH*orbit.meters_per_pixel
    t = gpu(target)
    ref = gpu(joints)
    initial = gpu(rot)
    anchor = gpu(loc)
    active = torch.ones(n, 1, 1, device="cuda")
    active[bind] = 0
    rotvec = torch.nn.Parameter(torch.zeros_like(anchor))
    shift = torch.nn.Parameter(torch.zeros_like(anchor))
    opt = torch.optim.Adam([{"params":[rotvec], "lr":.024}, {"params":[shift], "lr":.009}])
    feat = gpu(features)
    parents = torch.tensor(PARENTS[1:], device="cuda")
    gap = ref[1:]-ref[parents]
    rows = torch.arange(n, device="cuda")[:, None]
    target_floor = gpu(np.asarray(observations[3]))[:, :, 2]
    feet = [(v[:, 2]<.146) & (v[:, 0]*side>.04) & (v[:, 0]*side<.222) for side in (1, -1)]
    scale = gpu([1. if i<21 else .17 for i in range(1,len(joints))])
    scale[24] = 3
    # Centimetres. Allow control translations for deforming cloth and penalize
    # joint separation in the anatomy, especially where the right hand grips.
    def loss_h(x, beta=1.):
        return F.smooth_l1_loss(x, torch.zeros_like(x), beta=beta, reduction="none")
    def accel(x):
        return x.roll(1, 0) + x.roll(-1, 0) - 2*x
    from scipy.spatial import cKDTree
    from concurrent.futures import ThreadPoolExecutor
    def reverse(pair):
        src, dst = pair
        return cKDTree(src).query(dst)[1]
    sub = rng.choice(len(v), size=8800, replace=False)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i in range(iterations+1):
            if i in (iterations//2, 4*iterations//5, 19*iterations//20):
                for group in opt.param_groups:
                    group["lr"] *= .46
            world = exp_rotation(rotvec*active) @ initial
            pose = anchor + shift*active
            matrix = transforms(world, pose, ref)
            moved = feat @ matrix
            if i%18 == 0:
                matches = np.stack(list(pool.map(reverse, zip(moved.detach().cpu().numpy(), target))))
                rev = torch.tensor(matches, device="cuda")
            reverse_loss = loss_h((moved[rows, rev]-t)*100, 1.).mean()
            sample = ((moved[:, sub]-origin)/extent*2-1).flip((-1,)).reshape(n, 1, 1, -1, 3)
            signed = F.grid_sample(grid, sample, padding_mode="border", align_corners=True).reshape(n, -1)
            surface_loss = loss_h(signed*100, .75).mean()
            soles = torch.stack([moved[:, mask, 2].amin(1) for mask in feet], dim=1)
            contact = loss_h((soles-target_floor)*100, .3).mean()
            separation = pose[:, 1:] - pose[:, parents] - (world[:, parents] @ gap[None, :, :, None]).squeeze(-1)
            bone_loss = ((separation*100).square().sum(2)*scale).mean()
            smooth = accel(world).square().mean()*28 + accel(pose*100).square().mean()*.039
            anchor_loss = (loss_h(shift*100, 2.).mean() + rotvec.square().mean()*3.)
            loss = (surface_loss + 1.65*reverse_loss + .038*bone_loss + .013*anchor_loss
                    + smooth + .152*contact)
            if i%60 == 0 or i == iterations:
                print(i, "surface mm", round(signed.detach().abs().mean().item()*1000, 3),
                      "joint RMS mm", round(bone_loss.item()**.5*10, 2), "loss", round(loss.item(), 3), flush=True)
            if i == iterations:
                break
            opt.zero_grad()
            loss.backward()
            opt.step()
    output.mkdir(exist_ok=True, parents=True)
    posed = pose.detach().cpu().numpy()
    rotations = world.detach().cpu().numpy()
    local = rotations.copy()
    local[:, 1:] = rotations[:, PARENTS[1:]].transpose(0, 1, 3, 2) @ rotations[:, 1:]
    relative = posed.copy()
    relative[:, 1:] = np.einsum("fjba,fjb->fja", rotations[:, PARENTS[1:]],
                                     posed[:, 1:]-posed[:, PARENTS[1:]])
    binary = output/"priest-rig.glb"
    with TemporaryDirectory(dir=output) as temp:
        raw_glb = Path(temp)/"animated.glb"
        write_rig(source, raw_glb, NAMES, PARENTS, joints, tips, ids[inv], w[inv],
                  local, posed[:, 0], info["frame_ms"], label="Priest", translations=relative)
        normalize(raw_glb, binary)
    np.savez(output/"fit.npz", v=v, inv=inv, faces=inv[faces], weights=dense, joints=joints,
             tips=tips, pose=posed, rotations=rotations, target_floor=target_floor.cpu().numpy())
    write_json(output/"fit.json", dict(source=identity, frames=n, bones=NAMES, model_sha256=sha256(binary),
               elevation=info["elevation"], frame_ms=info["frame_ms"], iterations=iterations,
               mean_surface_error_mm=float(signed.detach().abs().mean().item()*1000)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cycle", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--iterations", type=int, default=360)
    args = cli.parse_args()
    fit(args.cycle, args.cache, args.output, args.iterations)
