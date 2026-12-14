"""Separate non-adjacent triangles by small, time-independent rest offsets."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
import trimesh

from reconstruct_cycle import sha256, write_json
from rig_gltf import read_glb, read_mesh, accessor, save_glb, TO_GLTF
from rig_weights import joint_frames


def update_bounds(tree, buf):
    # Recompute after float32 packing. The normal extrema can change by one ULP.
    for i, desc in enumerate(tree["accessors"]):
        if "min" in desc or "max" in desc:
            actual = accessor(tree, buf, i)
            desc["min"] = actual.min(0).tolist()
            desc["max"] = actual.max(0).tolist()


def axes(tri):
    edges = np.roll(tri, -1, 2)-tri
    normals = np.cross(edges[:,:,0],edges[:,:,1])
    cross = np.cross(edges[:,0,:,None], edges[:,1,None,:]).reshape(len(tri),9,3)
    plane = np.cross(edges,normals[:,:,None]).reshape(len(tri),6,3)
    result = np.concatenate((normals,cross,plane),1)
    result /= np.maximum(1e-14,np.linalg.norm(result,axis=2,keepdims=True))
    return np.concatenate([result, -result],axis=1)


def separate(rest, transform, offset, ticks, pairs, steps):
    # Evaluate the transform at the reported fraction of a frame.
    f = ticks//steps
    t = (ticks/steps-f)[:,None,None]
    s = np.stack((f, (f+1)%len(transform)),1)
    uv, ids = np.unique(pairs, return_inverse=True)
    ids = ids.reshape(-1,6)
    r = transform[s[:,:,None], pairs[:,None,:]]
    o = offset[s[:,:,None], pairs[:,None,:]]
    r = (1-t[...,None])*r[:,0]+t[...,None]*r[:,1]
    o = (1-t)*o[:,0]+t*o[:,1]
    v = rest[pairs]
    posed = np.einsum("nkij,nkj->nki", r,v)+o
    tri = posed.reshape(-1,2,3,3)
    candidates = axes(tri)
    # Choose the shallowest exit along a face normal or edge cross product.
    raw = np.einsum("nai,nki->nak", candidates, posed)
    gap = raw[:,:,3:].min(2) - raw[:,:,:3].max(2)
    gap[np.linalg.norm(candidates,axis=2)<.999] = -np.inf
    chosen = candidates[np.arange(len(gap)),gap.argmax(1)]
    dv = np.einsum("ni,nkij->nkj",chosen,r)
    base = np.einsum("ni,nki->nk",chosen,posed)*1000
    def objective(x):
        val = base+(dv*x.reshape(-1,3)[ids]).sum(2)
        err = np.maximum(0,.37+val[:,:3,None]-val[:,None,3:])
        coeff = np.c_[err.sum(2), -err.sum(1)]
        grad = np.zeros((len(uv),3))
        np.add.at(grad,ids,dv*coeff[:,:,None])
        return (np.sum(err**2)+.04*x@x)/2,grad.ravel()+.04*x
    sol = minimize(objective,np.zeros(3*len(uv)),method="L-BFGS-B",options={"maxiter":100},jac=True)
    disp = sol.x.reshape(-1,3)*.001
    rest[uv] += disp


def fix(source, output, blender, substeps):
    info = json.loads((source/"fit.json").read_bytes())
    path = source/"priest-rig.glb"
    tree, binary = read_glb(path)
    vertices, _, faces, _, _ = read_mesh(path)
    v, first, inv = np.unique(vertices,axis=0,return_index=True,return_inverse=True)
    rest = v.astype(float)
    attrs = tree["meshes"][0]["primitives"][0]["attributes"]
    ids = accessor(tree,binary,attrs["JOINTS_0"])[first]
    w = accessor(tree,binary,attrs["WEIGHTS_0"])[first]
    r,o = joint_frames(tree,binary)
    rot = np.einsum("fvjab,vj->fvab",r[:,ids],w)
    off = np.einsum("fvja,vj->fva",o[:,ids],w)
    output.mkdir(exist_ok=True,parents=True)
    dest = output/path.name
    report = output/"geometry.json"
    steps = 1
    script = Path(__file__).with_name("priest_check.py")
    history = []
    # Reuse an existing failure only when both the model digest and sampling
    # frequency match the requested export. All corrections are rechecked.
    if (source/"geometry.json").is_file() and (source/"geometry.npz").is_file():
        prior = json.loads((source/"geometry.json").read_bytes())
        if (prior["glb_sha256"] == sha256(path) and prior["substeps"] == substeps
                and prior["samples_with_crossings"]):
            steps = substeps
            with np.load(source/"geometry.npz") as raw:
                distance, pairs = cKDTree(rest).query(raw["triangles"])
                if distance.max() > 1e-5:
                    raise ValueError("Contact data mismatch")
                separate(rest,rot,off,raw["tick"],pairs,steps)
    for i in range(15):
        buf = bytearray(binary)
        positions = accessor(tree,buf,attrs["POSITION"])
        positions[:] = rest[inv]@TO_GLTF.T
        mesh = trimesh.Trimesh(rest,inv[faces],process=False)
        accessor(tree,buf,attrs["NORMAL"])[:] = mesh.vertex_normals[inv]@TO_GLTF.T
        update_bounds(tree,buf)
        save_glb(tree,buf,dest)
        info.update(model_sha256=sha256(dest),max_rest_offset_mm=float(np.linalg.norm(rest-v,axis=1).max()*1000))
        write_json(output/"fit.json",info)
        subprocess.run([str(blender),"--background","--factory-startup","--threads","4","--python-exit-code","1",
                        "--python",str(script),"--",str(output),str(report),"--substeps",str(steps)],
                       check=True, stdout=subprocess.DEVNULL)
        result = json.loads(report.read_bytes())
        row = [i,steps,result["samples_with_crossings"],result["max_pairs"],info["max_rest_offset_mm"]]
        history.append(row)
        print(row,flush=True)
        if not result["samples_with_crossings"]:
            if steps == substeps:
                write_json(output/"passes.json",history)
                return
            steps = min(steps*2 if steps<2 else (8 if steps<8 else substeps),substeps)
            continue
        with np.load(report.with_suffix(".npz")) as raw:
            distance, pairs = cKDTree(rest).query(raw["triangles"])
            if distance.max() > 1e-5:
                raise ValueError("Rest positions changed on import")
            separate(rest,rot,off,raw["tick"],pairs,steps)
        if np.linalg.norm(rest-v,axis=1).max() > .009:
            raise ValueError("Contact correction exceeds the local adjustment budget")
    raise ValueError("Check remaining contacts")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--blender",type=Path,required=True)
    cli.add_argument("--substeps",type=int,default=8)
    args = cli.parse_args()
    fix(args.source,args.output,args.blender,args.substeps)
