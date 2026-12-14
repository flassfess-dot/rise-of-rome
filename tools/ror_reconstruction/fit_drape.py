"""Refit the villager's back hem to the 32-view observations over the entire walk."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
import torch

from fit_wrap import check, export, skin
from refine_arms import neighbors, smooth
from rig_gltf import read_mesh
from rig_weights import joint_frames


def cloth(rgb):
    r, g, b = np.moveaxis(rgb.astype(float), -1, 0)
    return (b > 1.25*r) & (b > 1.15*g) & (b-r > 12)


def profiles(frames, masks, heights, radius, fallback=np.nan):
    """Robust rear extent (+Y in the reconstruction frame) at each height."""
    result = []
    for frame, mask in zip(frames, masks):
        samples = frame[mask]
        row = []
        for h in heights:
            points = samples[abs(samples[:, 2]-h) < radius, 1]
            row.append(np.percentile(points, 99) if len(points) else fallback)
        result.append(row)
    return np.array(result)


def optimize(v, tri, rotations, offsets, original, current, influence, profile):
    # Include the fixed one-ring to keep the boundary continuous.
    active = influence > .00001
    idx, inverse = np.unique(tri[active[tri].any(1)], return_inverse=True)
    p = v[idx]
    graph = neighbors(p, inverse.reshape(-1, 3)).tocsr()
    graph = sparse.diags(1/np.asarray(graph.sum(axis=1)).ravel()) @ graph
    lap = (sparse.eye(len(p)) - graph).tocoo()
    edges = np.stack(graph.nonzero(), axis=1)
    edges = edges[edges[:, 0] < edges[:, 1]]

    def gpu(a):
        return torch.as_tensor(a, dtype=torch.float32, device="cuda")

    op = torch.sparse_coo_tensor(np.array([lap.row, lap.col]), gpu(lap.data),
                                 lap.shape, device="cuda").coalesce()
    f = gpu(influence[idx])[:, None]
    ref, source = gpu(current[idx]), gpu(original[idx])
    weights0 = ref + f*(source-ref)
    poses = gpu(np.einsum("fjab,vb->vfja", rotations, p) + offsets[None])
    poses = poses.permute(0, 2, 1, 3).reshape(len(p), ref.shape[1], -1).contiguous()

    def positions(w):
        return torch.bmm(w[:, None, :], poses).reshape(len(p), -1, 3)

    goal, anchor = positions(weights0), positions(ref)
    x, y = torch.as_tensor(edges.T.copy(), device="cuda")
    original_edge = gpu(p[edges[:, 1]] - p[edges[:, 0]])
    scale = original_edge.norm(dim=1).clamp_min(.005)
    frame_rot = gpu(rotations.transpose(1, 0, 2, 3).reshape(ref.shape[1], -1))
    avg = (weights0 @ frame_rot).reshape(len(p), -1, 3, 3)
    rotated = ((avg[x] + avg[y]) * .5 @ original_edge[:, None, :, None]).squeeze(-1)
    curvature = (avg @ gpu(lap @ p)[:, None, :, None]).squeeze(-1)
    anchor_edge = anchor[y] - anchor[x]
    denom = anchor_edge.norm(dim=-1).clamp_min(.005)

    # Target the outer surface only. Do not flatten the complete cross section.
    frame_ids = torch.arange(len(profile), device="cuda")[None, :]
    level = ((anchor[:, :, 2]-.4)*100).round().long().clamp(0, profile.shape[1]-1)
    limit = gpu(profile)[frame_ids, level]
    outer = (torch.sigmoid((anchor[:, :, 1]-.06)*50)
             * torch.sigmoid((anchor[:, :, 2]-.51)*55)
             * torch.sigmoid((.83-anchor[:, :, 2])*55)
             * torch.sigmoid((anchor[:, :, 1]-limit+.05)*75))

    # Keep four glTF slots throughout the solve, prioritizing the support rig.
    movable = (source+ref) > .000001
    logits = torch.nn.Parameter((.96*ref + .04*weights0).clamp_min(.003).log())
    with torch.no_grad():
        combined = torch.softmax(logits.masked_fill(~movable, -50.), dim=1)
        keep = torch.topk(combined + ref*500., 4, dim=1).indices
        movable &= torch.zeros_like(movable).scatter_(1, keep, True)
    optimizer = torch.optim.Adam([logits], lr=.042)
    for step in range(801):
        if step in (570, 730):
            optimizer.param_groups[0]["lr"] = .012 if step == 570 else .003
        w = torch.softmax(logits.masked_fill(~movable, -50.), dim=1)
        w = torch.where(f > 1.e-5, w, ref)
        if step == 800:
            break
        moved = positions(w)
        actual = moved[y] - moved[x]
        edge_loss = ((actual-rotated)/scale[:, None, None]).square().sum(2).mean()
        bend = torch.sparse.mm(op, moved.reshape(len(p), -1)).reshape_as(moved)
        curvature_loss = ((bend-curvature)*250).square().sum(2).mean()
        follow = ((moved-goal)*75).square().sum(2).mean()
        drift = (actual-anchor_edge).norm(dim=2)/denom
        barrier = torch.relu(drift-.48).square().mean()
        profile_loss = (((moved[:, :, 1]-limit)*130).square()*outer).mean()
        loss = follow*.25 + 1.2*edge_loss + 2*curvature_loss + 340*barrier + profile_loss*2.7
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    out = current.copy()
    out[idx] = w.detach().cpu().numpy()
    return out, active


def build(early, before, observations, output, blender):
    source = before / "villager-rig.glb"
    camera = before / "rendered" / "render.json"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    info = json.loads(camera.read_bytes())
    if info["model_sha256"] != digest or (info["frames"], info["directions"]) != (45, 32):
        raise ValueError("Expected registered renders of the source walk")
    if output.exists():
        raise FileExistsError("Choose a fresh output directory")
    tree, binary, v, tri, inv, names, w, _, _ = skin(source)
    early_rig = skin(early / source.name)
    if (early_rig[5] != names or not np.array_equal(v, early_rig[2])
            or not np.array_equal(tri, early_rig[3])):
        raise ValueError("Drape reference and current mesh must share topology and joints")
    rotations, offsets = joint_frames(tree, binary)
    with np.load(observations) as raw:
        cloud, blue = raw["points"], cloth(raw["colors"])
    if len(cloud) != len(rotations) or not blue.any(1).all():
        raise ValueError("Need cloth samples for every pose")
    goal = profiles(cloud, blue, np.arange(.40, 1.001, .01), .027, .16)
    goal = gaussian_filter1d(goal, 2, axis=1)
    _, y, z = v.T
    left, right = names.index("Thigh.L"), names.index("Thigh.R")
    arms = [i for i, n in enumerate(names) if n.startswith(("UpperArm", "Forearm", "Hand"))]
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent, prefix=".drape-") as work:
        temp = Path(work)
        stage = temp / "validated"
        stage.mkdir()
        candidate = stage / source.name
        report, hits = stage / "motion.json", temp / "contacts.npy"

        # Share some of the trailing leg's pull. Always re-read the packed weights.
        support = smooth((z-.405)/.118)*(1-smooth((z-.62)/.18))*smooth((y+.160)/.30)
        transfer = .20*support*w[:, left]
        shared = w.copy()
        shared[:, left] -= transfer
        shared[:, right] += transfer
        export(tree, binary, inv, shared, transfer > .000001, candidate)
        reference = skin(candidate)[6]

        influence = smooth((z-.425)/.115)*(1-smooth((z-.81)/.13))*smooth((y+.1)/.18)
        influence[w[:, arms].sum(1) > .25] = 0
        influence *= smooth((z-.47)/.08)*(1-smooth((z-.77)/.065))
        fitted, active = optimize(v, tri, rotations, offsets, early_rig[6], reference, influence, goal)
        export(tree, binary, inv, fitted, active | (abs(reference-w).max(1) > .00001), candidate)
        fitted = skin(candidate)[6]

        # A stronger local correction exposes secondary folds. Fit the final
        # support to the union of both contact sets, from the unmodified solve.
        contacts = []
        for amount, core in ((.55, .008), (.38, .010)):
            check(blender, candidate, camera, report, 1, hits)
            contacts.append(np.load(hits))
            if not any(map(len, contacts)):
                break
            distance = cKDTree(np.vstack(contacts)).query(v)[0]
            retain = 1 - amount*(1-smooth((distance-core)/.085))
            final = reference + (fitted-reference)*retain[:, None]
            export(tree, binary, inv, final, abs(final-w).max(1) > 1.e-6, candidate)

        audit = check(blender, candidate, camera, report, 8, hits)
        if audit["cycle"]["all"]["poses"] or audit["loop_vertex_error_m"] > .00001:
            raise ValueError("Walk failed the dense collision or seam test")
        metrics = measure(source, v, tri, w, skin(candidate)[6], arms, rotations, offsets, cloud, blue)
        if metrics["after"]["mean_error_mm"] >= metrics["before"]["mean_error_mm"]:
            raise ValueError("No improvement in the back profile")
        result = {"source_sha256": digest, "glb_sha256": audit["glb_sha256"],
                  "contact_vertices_per_pass": list(map(len, contacts)), "rear_profile": metrics}
        (stage/"drape.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
        stage.rename(output)
        print(result)


def measure(source, v, tri, before, after, arms, rotations, offsets, cloud, blue):
    # Evaluate unsmoothed sections, using the same material selection for both rigs.
    _, _, faces, uv, image = read_mesh(source)
    xy = (uv[faces].mean(axis=1)*image.shape[1::-1]).astype(int)
    fabric = np.zeros(len(v), dtype=bool)
    pixels = image[xy[:, 1].clip(0, image.shape[0]-1), xy[:, 0].clip(0, image.shape[1]-1)]
    fabric[np.unique(tri[cloth(pixels)])] = True
    fabric &= before[:, arms].sum(1) < .25
    levels = np.arange(.55, .851, .025)
    goal = profiles(cloud, blue, levels, .025)
    values = {}
    for key, weights in (("before", before), ("after", after)):
        poses = (np.einsum("ij,ijk->ik", weights, np.einsum("jab,ib->ija", r, v)+o)
                 for r, o in zip(rotations, offsets))
        profile = profiles(poses, [fabric]*len(goal), levels, .025)
        error = abs(profile-goal)*1000
        values[key] = {"mean_error_mm": float(np.nanmean(error)),
                       "phase_22_mean_error_mm": float(np.nanmean(error[22])),
                       "phase_22_max_rear_extent_mm": float(np.nanmax(profile[22])*1000)}
    return values


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("early", type=Path, help="Walk with arm clearance, before hem correction")
    cli.add_argument("before", type=Path, help="Collision-free wrap walk")
    cli.add_argument("observations", type=Path, help="rig-observations/surfaces.npz")
    cli.add_argument("output", type=Path)
    cli.add_argument("--blender", type=Path, required=True)
    args = cli.parse_args()
    build(args.early, args.before, args.observations, args.output, args.blender)
