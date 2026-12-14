"""Smooth the skinning field around folds found by the Blender re-import test."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import torch

from fit_wrap import export
from priest_rig import ramp
from reconstruct_cycle import sha256, write_json
from rig_gltf import read_glb, read_mesh, accessor
from rig_weights import joint_frames


def refine(source, contacts, output, radius=.060, steps=350):
    path = source/"priest-rig.glb"
    tree, binary = read_glb(path)
    vertices, _, faces, _, _ = read_mesh(path)
    v, first, inv = np.unique(vertices, axis=0, return_index=True, return_inverse=True)
    faces = inv[faces]
    attrs = tree["meshes"][0]["primitives"][0]["attributes"]
    ids = accessor(tree, binary, attrs["JOINTS_0"])[first]
    weights = accessor(tree, binary, attrs["WEIGHTS_0"])[first]
    R, off = joint_frames(tree, binary)
    joints = len(tree["skins"][0]["joints"])
    base = np.zeros((len(v), joints))
    np.add.at(base,(np.arange(len(v))[:,None], ids), weights)
    contact = np.vstack([np.load(x) for x in contacts])
    distance = cKDTree(contact).query(v)[0]
    influence = 1-ramp((distance-.012)/radius) if len(contact) else np.zeros(len(v))
    if not len(contact):
        output.mkdir(exist_ok=True, parents=True)
        (output/path.name).write_bytes(path.read_bytes())
        (output/'fit.json').write_bytes((source/'fit.json').read_bytes())
        return
    active = influence > 0
    idx, sub = np.unique(faces[active[faces].any(1)], return_inverse=True)
    sub = sub.reshape(-1, 3)
    pairs = np.concatenate((sub[:,[0,1]], sub[:,[1,2]], sub[:,[2,0]]))
    pairs = np.unique(np.sort(pairs, axis=1),axis=0)
    # Estimate a local affine map for each edge from nearby posed samples.
    a, b = idx[pairs.T]
    middle = (v[a]+v[b])*.5
    near = cKDTree(v).query(middle, k=42)[1]
    src = v[near]-middle[:,None]
    scale = np.linalg.norm(src,axis=2).max(1).clip(.012)
    A = np.concatenate([src, np.ones_like(src[:,:,:1])],2)
    lhs = A.transpose(0,2,1)@A
    lhs[:, :3,:3] += (scale**2*.035)[:,None,None]*np.eye(3)[None]
    delta = v[b]-v[a]
    coeff = np.einsum("ni,nij->nj", np.c_[delta,np.zeros(len(a))],
                       np.linalg.solve(lhs,A.transpose(0,2,1)))
    goal = []
    for r,o in zip(R,off):
        posed = np.einsum("vi,vij->vj", base, np.einsum("iab,vb->via",r,v)+o)
        goal.append(np.einsum("nk,nkj->nj",coeff,posed[near]-posed[near].mean(1,keepdims=True)))
    def gpu(a):
        return torch.as_tensor(np.asarray(a),device="cuda",dtype=torch.float32)
    target = gpu(np.stack(goal,1))
    edge_length = gpu(np.linalg.norm(delta,axis=1).clip(.002))[:,None,None]
    x, y = torch.as_tensor(pairs.T.copy(),device="cuda")
    original = gpu(weights[idx])
    basis = gpu(np.einsum("fvjab,vb->vfja",R[:,ids[idx]],v[idx])+off[:,ids[idx]].transpose(1,0,2,3))
    basis = basis.permute(0,2,1,3).reshape(len(idx),4,-1).contiguous()
    def positions(w):
        return torch.bmm(w[:,None],basis).reshape(len(idx),-1,3)
    anchor = positions(original)
    keep = gpu(influence[idx])[:,None]
    logits = torch.nn.Parameter(original.clamp_min(.0003).log())
    optim = torch.optim.Adam([logits],lr=.047)
    for i in range(steps+1):
        if i in (steps//2,steps*4//5):
            optim.param_groups[0]["lr"] *= .32
        w = torch.softmax(logits.masked_fill(original==0,-60),dim=1)
        w = original+keep*(w-original)
        if i==steps:
            break
        moved = positions(w)
        error = ((moved[y]-moved[x]-target)/edge_length).square().sum(2)
        loss = error.mean() + 1.6*error.amax(1).mean() + .022*((moved-anchor)*100).square().mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
    packed = weights.copy()
    packed[idx] = w.detach().cpu().numpy()
    base.fill(0)
    np.add.at(base,(np.arange(len(v))[:,None],ids),packed)
    output.mkdir(exist_ok=True, parents=True)
    dest = output/path.name
    export(tree,binary,inv,base,active,dest)
    info = json.loads((source/"fit.json").read_bytes())
    info.update(model_sha256=sha256(dest), refined_vertices=int(active.sum()))
    write_json(output/"fit.json",info)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("contacts",type=Path,nargs="+")
    cli.add_argument("--radius",type=float,default=.060)
    args = cli.parse_args()
    refine(args.source,args.contacts,args.output,args.radius)
