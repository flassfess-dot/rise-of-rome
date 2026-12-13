"""Fit a shared linear-blend skeleton to 45 independently reconstructed, textured poses."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from rig_data import build_data, samples, QUANTIZATION
from rig_gltf import read_mesh, write_rig
from rig_villager import NAMES, INDEX, PARENTS, bind_weights, observe


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-10)


def initial_motion(nodes, ends, bind):
    joints, tips = nodes[bind], ends[bind]
    def hip_basis(j):
        x = unit(j[:,INDEX["Thigh.L"]] - j[:,INDEX["Thigh.R"]])
        z = unit(j[:,1] - j[:,0])
        y = unit(np.cross(z,x))
        return np.stack((np.cross(y,z),y,z),axis=-1)
    hips = hip_basis(nodes)
    rotations = []
    globals_ = []
    for j, parent in enumerate(PARENTS):
        if parent < 0:
            world = hips @ hips[bind].T
            local = world
        else:
            prev = globals_[parent]
            src = unit(prev @ (tips[j]-joints[j]))
            dst = unit(ends[:,j]-nodes[:,j])
            axis = np.cross(src,dst)
            angle = np.arctan2(np.linalg.norm(axis,axis=1),(src*dst).sum(axis=1))
            world = Rotation.from_rotvec(unit(axis)*angle[:,None]).as_matrix() @ prev
            local = prev.transpose(0,2,1) @ world
        globals_.append(world)
        rotations.append(local)
    rot = np.stack(rotations,axis=1)
    rot[bind] = np.eye(3)
    return rot


def exp_rotation(v):
    a,b,c = v.unbind(-1)
    zero = torch.zeros_like(a)
    k = torch.stack((zero,-c,b,c,zero,-a,-b,a,zero),dim=-1).reshape(*v.shape[:-1],3,3)
    theta = torch.linalg.vector_norm(v,dim=-1)[...,None,None]
    return (torch.eye(3,device=v.device) + torch.sinc(theta/torch.pi)*k
            + .5*torch.sinc(theta/(2*torch.pi)).square()*(k@k))


def forward_kinematics(local, origins, root):
    rotations, joints = [], []
    for j,parent in enumerate(PARENTS):
        if parent < 0:
            rotations.append(local[:,j])
            joints.append(root)
        else:
            rotations.append(rotations[parent] @ local[:,j])
            joints.append(joints[parent] + rotations[parent] @ (origins[j]-origins[parent]))
    return torch.stack(rotations,dim=1), torch.stack(joints,dim=1)


def transforms(rotation, posed, bind):
    offset = posed - (rotation @ bind[None,:,:,None]).squeeze(-1)
    return torch.cat((rotation,offset[...,None]),dim=3).transpose(2,3).reshape(len(posed),-1,3)


def correspondences(pos, normal, colors, target_p, target_n, target_c):
    pos, normal = pos.detach().cpu().numpy(), normal.detach().cpu().numpy()
    forward, reverse = [], []
    for i, (p,n) in enumerate(zip(pos,normal)):
        src = np.concatenate((p,.030*n,.055*colors),axis=1)
        dst = np.concatenate((target_p[i],.030*target_n[i],.055*target_c[i]),axis=1)
        forward.append(cKDTree(dst).query(src)[1])
        reverse.append(cKDTree(src).query(dst)[1])
    return (torch.as_tensor(np.stack(forward),device="cuda"),
            torch.as_tensor(np.stack(reverse),device="cuda"))


def fit(cycle, cache, out, iterations=260, bind=0):
    start = time.perf_counter()
    build_data(cycle,cache)
    cfg = json.loads((cycle / "cycle.json").read_text(encoding="utf-8"))
    data = np.load(cache / "surfaces.npz")
    targets, colors = data["points"], data["colors"]
    observed, tips = map(np.stack,zip(*(observe(p,c) for p,c in zip(targets,colors))))
    count, nj = len(observed),len(NAMES)
    base = cycle / "phases" / f"{bind:02}" / "model.glb"
    verts,normals,faces,uv,image = read_mesh(base)
    indices,weights = bind_weights(verts,faces,uv,image,observed[bind],tips[bind])
    dense = np.zeros((len(verts),nj),np.float32)
    np.put_along_axis(dense,indices,weights,axis=1)
    ones = np.ones((len(verts),1),np.float32)
    vertex_features = (dense[:,:,None]*np.hstack((verts,ones))[:,None]).reshape(len(verts),-1)
    rest,rest_norm,rest_color,vertex_ids,bary = samples(verts,normals,faces,uv,image,6800,88143)
    sample_features = (vertex_features[vertex_ids]*bary[:,:,None]).sum(axis=1)
    dense_sample = (dense[vertex_ids]*bary[:,:,None]).sum(axis=1)
    norm_features = (dense_sample[:,:,None]*rest_norm[:,None]).reshape(len(rest),-1)
    rgb = rest_color.astype(np.float32)/255
    target_p = targets[:,:7600].copy()
    target_n = data["normals"][:,:7600].astype(np.float32)
    target_c = colors[:,:7600].astype(np.float32)/255
    def gpu(a):
        return torch.as_tensor(np.asarray(a),device="cuda",dtype=torch.float32)
    surface, normal_feature = gpu(sample_features),gpu(norm_features)
    fields = gpu(np.load(cache/"fields.npy",mmap_mode="c"))[:,None]*QUANTIZATION
    grid_origin = gpu(data["field_origin"])
    extent = (gpu(fields.shape[2:])-1)*float(data["field_pitch"])
    ref_j,ref_e = gpu(observed[bind]),gpu(tips[bind])
    smooth = lambda v: gaussian_filter1d(v,.60,axis=0,mode="wrap")
    obs, ends = gpu(smooth(observed)), gpu(smooth(tips))
    initial = gpu(initial_motion(observed,tips,bind))
    root_initial = gpu(observed[:,0])
    fixed = torch.ones(count,1,1,device="cuda")
    fixed[bind] = 0
    delta = torch.nn.Parameter(torch.zeros((count,nj,3),device="cuda"))
    root_delta = torch.nn.Parameter(torch.zeros((count,3),device="cuda"))
    joint_offset = torch.nn.Parameter(torch.zeros((nj,3),device="cuda"))
    optim = torch.optim.Adam([{"params":[delta],"lr":.014},{"params":[root_delta],"lr":.004},
                              {"params":[joint_offset],"lr":.002}])
    target_pts = gpu(target_p)
    ids = torch.arange(count,device="cuda")[:,None]
    low_features = []
    for s in (-1,1):
        ids_foot = (verts[:,0]*s>.015) & (verts[:,2]<.22)
        low_features.append(gpu(vertex_features[ids_foot]))
    ground = gpu(json.loads((cycle/"rendered"/"render.json").read_text(encoding="utf-8"))["feet_m"])[:,:,2]
    region = gpu(np.where(rest[:,2]<.49,1.35,1.)*np.where(np.abs(rest[:,0])>.235,1.25,1.))
    joint_weight = gpu([.32 if "Skirt" in n or "Shin" in n else .7 if n in ("Neck","Chest") else 1.0 for n in NAMES])
    def huber(v,beta=1.0):
        a=v.abs()
        return torch.where(a<beta,.5*v.square()/beta,a-.5*beta)
    def distance(pos):
        grid = ((pos-grid_origin)/extent*2-1).flip((-1,)).reshape(count,1,1,-1,3)
        return F.grid_sample(fields,grid,padding_mode="border",align_corners=True).reshape(count,-1)
    def cyclic_accel(a):
        return a.roll(1,0) + a.roll(-1,0) - 2*a

    history = []
    fwd = rev = None
    for step in range(iterations+1):
        if step in (iterations//2, (iterations*4)//5):
            for group in optim.param_groups:
                group["lr"] *= .40
        actual_bind = ref_j+joint_offset
        root = root_initial + root_delta*fixed[:,0] + joint_offset[0]
        local = exp_rotation(delta*fixed) @ initial
        world,posed = forward_kinematics(local,actual_bind,root)
        tx = transforms(world,posed,actual_bind)
        positions = surface @ tx
        signed = distance(positions)
        silhouette_loss = (huber(signed*100,.65)*region[None]).mean()
        posed_ends = posed + (world @ (ref_e-ref_j)[None,:,:,None]).squeeze(-1)
        landmarks = (huber((posed-obs)*100,1.8)*joint_weight[None,:,None]).mean()
        landmarks += .65*(huber((posed_ends-ends)*100,1.8)*joint_weight[None,:,None]).mean()
        soles = torch.stack([(f @ tx)[:,:,2].amin(dim=1) for f in low_features],dim=1)
        contact = huber((soles-ground)*100,.40).mean()
        if step % 28==0:
            posed_normal = F.normalize(normal_feature @ world.transpose(2,3).reshape(count,-1,3),dim=-1)
            fwd,rev = correspondences(positions,posed_normal,rgb,target_p,target_n,target_c)
        obs_forward = target_pts[ids,fwd]
        pred_reverse = positions[ids,rev]
        icp = (huber((positions-obs_forward)*100,1.0).mean()
               + huber((pred_reverse-target_pts)*100,1.0).mean())
        smoothness = (18*cyclic_accel(local).square().mean()
                      + .08*cyclic_accel(root*100).square().mean())
        loss = (silhouette_loss + .39*icp + .18*landmarks + .26*contact + smoothness
                + .06*delta.square().mean() + .06*(joint_offset*100).square().mean())
        if step % 40==0 or step==iterations:
            value = float(signed.detach().abs().mean()*1000)
            print(f"Iteration {step}: mean surface residual {value:.2f} mm, "
                  f"sole-height MAE {float((soles-ground).detach().abs().mean()*1000):.2f} mm",flush=True)
            history.append({"iteration":step,"surface_residual_mm":value})
        if step==iterations:
            break
        optim.zero_grad()
        loss.backward()
        optim.step()
    out.mkdir(exist_ok=True,parents=True)
    j=actual_bind.detach().cpu().numpy()
    tail=(ref_e+joint_offset).detach().cpu().numpy()
    for bone in range(nj):
        for child in np.flatnonzero(PARENTS == bone):
            if np.allclose(tips[bind,bone], observed[bind,child]):
                tail[bone] = j[child]
                break
    local=local.detach().cpu().numpy()
    root=root.detach().cpu().numpy()
    with TemporaryDirectory(dir=out) as tmp:
        glb=Path(tmp)/"villager-rig.glb"
        write_rig(base,glb,NAMES,PARENTS,j,tail,indices,weights,local,root,cfg["frame_ms"])
        glb.replace(out/glb.name)
    report = {"bind_phase":bind,"frames":count,"frame_ms":cfg["frame_ms"],"bones":NAMES,
              "faces":len(faces),"max_vertex_influences":int(weights.shape[1]),
              "source_sha256":[ph["model_sha256"] for ph in cfg["phases"]],"history":history,
              "glb_sha256":hashlib.sha256((out/"villager-rig.glb").read_bytes()).hexdigest(),
              "seconds":round(time.perf_counter()-start,2),"gpu":torch.cuda.get_device_name()}
    (out/"fit.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cycle",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--cache",type=Path,required=True)
    parser.add_argument("--iterations",type=int,default=260)
    args=parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    fit(args.cycle,args.cache,args.output,args.iterations)


if __name__=="__main__":
    main()
