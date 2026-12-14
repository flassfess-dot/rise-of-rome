"""Constrain the existing joint weights around the hem to a smooth, non-folding walk."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
import torch

from refine_arms import smooth, neighbors
from rig_gltf import read_mesh, read_glb, accessor, save_glb
from rig_weights import joint_frames


def skin(source):
    tree, binary = read_glb(source)
    raw, _, faces, uv, image = read_mesh(source)
    v, first, inv = np.unique(raw, axis=0, return_index=True, return_inverse=True)
    tri = inv[faces]
    names = [tree["nodes"][j]["name"] for j in tree["skins"][0]["joints"]]
    attributes = tree["meshes"][0]["primitives"][0]["attributes"]
    ids = accessor(tree, binary, attributes["JOINTS_0"])[first]
    weights = accessor(tree, binary, attributes["WEIGHTS_0"])[first]
    old = np.zeros((len(v), len(names)), dtype=np.float64)
    np.add.at(old, (np.arange(len(v))[:, None], ids), weights)
    graph = neighbors(v, tri).tocsr()
    graph.data = 1 / graph.data
    xy = (uv[faces].mean(axis=1) * image.shape[1::-1]).astype(int)
    r, g, b = image[xy[:, 1].clip(0, image.shape[0]-1), xy[:, 0].clip(0, image.shape[1]-1)].astype(float).T
    blue = (b > 1.25*r) & (b > 1.15*g) & (b-r > 12)
    garment = old[:, [i for i, n in enumerate(names) if n.startswith("Skirt")]].sum(1)
    seeds = np.unique(tri[blue & (garment[tri].mean(1) > .005)])
    distance = dijkstra(graph, directed=False, indices=seeds, min_only=True)
    x, _, z = v.T
    # A continuous reference across the shared lower shell. Bring the wrap along
    # with each advancing thigh, then transfer motion to the pelvis at the belt.
    opening = smooth((z - .375) / .205)
    width = .023 + .102 * opening
    left = smooth(.5 + (x + .002 + .022 * opening) / (2 * width))
    pelvis = smooth((z - .56) / .40)
    shin = 1 - smooth((z - .355) / .185)
    spine = .66 * smooth((z - .91) / .25)
    base = np.zeros_like(old)
    base[:, names.index("Hips")] = pelvis * (1 - spine)
    base[:, names.index("Spine")] = pelvis * spine
    for side, amount in (("L", left), ("R", 1-left)):
        leg = (1-pelvis) * amount
        base[:, names.index("Thigh." + side)] = leg * (1-shin)
        base[:, names.index("Shin." + side)] = leg * shin
    mask = (1 - smooth((distance - .13)/.17)) * smooth((z-.24)/.11) * (1-smooth((z-1.055)/.13))
    # Below the hem, a shin must follow its own knee even along the inner seam.
    mask = np.maximum(mask, smooth((z-.24)/.066) * (1-smooth((z-.49)/.05)))
    mask[old[:, [i for i,n in enumerate(names) if n.startswith(("UpperArm", "Forearm", "Hand"))]].sum(1) > .25] = 0
    base = old + mask[:, None] * (base-old)
    # Keep the narrow back seam on one continuous pelvis/spine field.
    belt = smooth((z-.945) / .036) * (1-smooth((z-1.070) / .098)) * (mask * 5).clip(0, 1)
    waistband = np.zeros_like(old)
    waistband[:, names.index("Hips")] = 1 - spine
    waistband[:, names.index("Spine")] = spine
    base += belt[:, None] * (waistband - base)
    return tree, binary, v, tri, inv, names, old, base, mask


def export(tree, binary, inv, weights, changed, output):
    buf = bytearray(binary)
    attr = tree["meshes"][0]["primitives"][0]["attributes"]
    ids = np.argsort(-weights, axis=1, kind="stable")[:, :4]
    w = np.take_along_axis(weights, ids, axis=1)
    w[w < 1e-6] = 0
    ids[w == 0] = 0
    w /= w.sum(axis=1, keepdims=True)
    select = changed[inv]
    for key, values in (("JOINTS_0", ids), ("WEIGHTS_0", w)):
        data = accessor(tree, buf, attr[key])
        data[select] = values[inv[select]]
        desc = tree["accessors"][attr[key]]
        if "min" in desc:
            desc["min"], desc["max"] = data.min(0).tolist(), data.max(0).tolist()
    save_glb(tree, buf, output)


def fit(source, destination, strength=7.):
    tree, binary, v, tri, inv, names, old, base, mask = skin(source)
    rotations, offsets = joint_frames(tree, binary)
    # Match the original walk and its folds, while keeping the local motion
    # of each neighboring pair close to the smooth, collision-free reference.
    active = mask > 0
    region = tri[active[tri].any(1)]
    idx, inverse = np.unique(region, return_inverse=True)
    region = inverse.reshape(-1, 3)
    coords = v[idx]
    pairs = np.concatenate([region[:, [0,1]], region[:, [1,2]], region[:, [2,0]]])
    near = cKDTree(coords).query(coords, k=7)[1][:, 1:]
    pairs = np.vstack([pairs, np.column_stack([np.repeat(np.arange(len(idx)), near.shape[1]), near.ravel()])])
    pairs = np.unique(np.sort(pairs, axis=1), axis=0)
    pairs = pairs[pairs[:,0] != pairs[:,1]]
    def gpu(data):
        return torch.as_tensor(data, dtype=torch.float32, device="cuda")
    original, reference = gpu(old[idx]), gpu(base[idx])
    frozen = torch.as_tensor(~active[idx], device="cuda")
    lhs, rhs = torch.as_tensor(pairs.T.copy(), device="cuda")
    moved = gpu(np.einsum("fjab,vb->vfja", rotations, coords) + offsets[None])
    moved = moved.permute(0, 2, 1, 3).reshape(len(idx), len(names), -1).contiguous()
    def positions(w):
        return torch.bmm(w[:,None,:], moved).reshape(len(idx), -1, 3)
    target = positions(original)
    safe = positions(reference)
    lengths = (safe[lhs] - safe[rhs]).norm(dim=2).clamp_min(.005)
    # Reserve the main influences of the reference even when an existing fold
    # pulls in the opposite direction. Spare slots can follow the wrap bones.
    available = torch.topk(reference * 1000 + original, 4, dim=1).indices
    movable = torch.zeros_like(original, dtype=torch.bool).scatter_(1, available, True)
    movable &= (original + reference > 1e-7)
    low = gpu(smooth((coords[:,2]-.39)/.095) * (1-smooth((coords[:,2]-.72)/.18)))
    strength_mask = low[:,None] * gpu(mask[idx])[:,None]
    frozen = frozen | (strength_mask[:,0] < .00001)
    initial = reference + .03 * original
    logits = torch.nn.Parameter(initial.clamp_min(.005).log())
    optimizer = torch.optim.Adam([logits], lr=.045)
    for step in range(501):
        if step == 320:
            optimizer.param_groups[0]["lr"] = .012
        if step == 440:
            optimizer.param_groups[0]["lr"] = .003
        blend = torch.softmax(logits.masked_fill(~movable, -40.), dim=1)
        w = reference + strength_mask * (blend - reference)
        w = torch.where(frozen[:,None], reference, w)
        posed = positions(w)
        delta = posed - safe
        strain = (delta[lhs] - delta[rhs]).norm(dim=2) / lengths
        follow = ((posed-target)*35).square().sum(2).mean()
        smooth_loss = strain.square().mean() + 40 * (strain-.40).clamp_min(0).square().mean()
        loss = follow + strength * smooth_loss
        if step < 500:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    fitted = old.copy()
    fitted[idx] = w.detach().cpu().numpy()
    export(tree, binary, inv, fitted, active, destination)
    return tree, binary, v, inv, fitted, base, active


def check(blender, model, camera, report, substeps, hits):
    script = Path(__file__).with_name("audit_wrap_motion.py")
    subprocess.run([str(blender), "--background", "--factory-startup", "--threads", "4", "--python-exit-code",
                    "1", "--python", str(script), "--", str(model), str(camera), str(report),
                    "--substeps", str(substeps), "--hits", str(hits)], check=True)
    return json.loads(report.read_bytes())


def build(original, output, blender):
    source = original / "villager-rig.glb"
    camera = original / "rendered" / "render.json"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    info = json.loads(camera.read_bytes())
    if info["model_sha256"] != digest or info["frames"] != 45:
        raise ValueError("Expected registered renders of the source 45-phase walk")
    if output.exists():
        raise FileExistsError("Choose a fresh output directory")
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent, prefix=".wrap-") as work:
        temp = Path(work)
        stage = temp / "validated"
        stage.mkdir()
        candidate = stage / source.name
        report, hits = stage / "motion.json", temp / "contacts.npy"
        tree, binary, v, inv, fitted, reference, active = fit(source, candidate)
        retain = np.ones(len(v))
        history = []
        for iteration in range(10):
            for substeps in (2, 8):
                audit = check(blender, candidate, camera, report, substeps, hits)
                contacts = np.load(hits)
                history.append({"iteration": iteration, "samples": audit["samples"],
                                "crossings": audit["cycle"]["all"], "contact_vertices": len(contacts)})
                print(history[-1], flush=True)
                if len(contacts):
                    break
            if not len(contacts):
                if audit["loop_vertex_error_m"] > .00001:
                    raise ValueError("Loop endpoints do not coincide")
                break
            # Relax weights locally near colliding triangles. The support includes
            # the reference joints, so the four-slot export preserves this blend.
            distance = cKDTree(contacts).query(v)[0]
            radius = .11 + .025 * iteration
            retain = np.minimum(retain, smooth((distance-.015)/radius))
            weights = reference + retain[:,None] * (fitted-reference)
            export(tree, binary, inv, weights, active, candidate)
        else:
            raise ValueError("A collision-free export could not be verified")
        manifest = {"source_sha256": digest, "glb_sha256": audit["glb_sha256"], "iterations": history}
        (stage/"wrap.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
        stage.rename(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("original", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--blender", type=Path, required=True)
    args = cli.parse_args()
    build(args.original.resolve(), args.output.resolve(), args.blender.resolve())
