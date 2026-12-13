"""Refine one set of skin weights against all poses while controlling surface stretch."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from rig_data import QUANTIZATION
from rig_gltf import TO_GLTF, accessor, read_glb, read_mesh


def joint_frames(tree, data):
    skin, = tree["skins"]
    clip, = tree["animations"]
    joints = skin["joints"]
    parents = {child:parent for parent,node in enumerate(tree["nodes"]) for child in node.get("children",[])}
    samplers = { (c["target"]["node"],c["target"]["path"]): clip["samplers"][c["sampler"]]
                 for c in clip["channels"]}
    count = len(accessor(tree,data,clip["samplers"][0]["input"]))-1
    global_ = {}
    for j in joints:
        node=tree["nodes"][j]
        transform=np.tile(np.eye(4),(count,1,1))
        transform[:,:3,3]=node["translation"]
        key=(j,"translation")
        if key in samplers:
            transform[:,:3,3]=accessor(tree,data,samplers[key]["output"])[:-1]
        rotation=accessor(tree,data,samplers[j,"rotation"]["output"])[:-1]
        transform[:,:3,:3]=Rotation.from_quat(rotation).as_matrix()
        parent=parents.get(j)
        global_[j]=global_[parent]@transform if parent in global_ else transform
    bind_inv=accessor(tree,data,skin["inverseBindMatrices"]).reshape(-1,4,4).transpose(0,2,1)
    tx=np.stack([global_[j] for j in joints],axis=1)@bind_inv[None]
    return (TO_GLTF.T@tx[:,:,:3,:3]@TO_GLTF).astype(np.float32), (tx[:,:,:3,3]@TO_GLTF).astype(np.float32)


def write_weights(source,destination,indices,weights):
    raw=Path(source).read_bytes()
    tree,buf=read_glb(source)
    binary=bytearray(buf)
    attrs=tree["meshes"][0]["primitives"][0]["attributes"]
    accessor(tree,binary,attrs["JOINTS_0"])[:]=indices
    accessor(tree,binary,attrs["WEIGHTS_0"])[:]=weights
    Path(destination).write_bytes(raw[:len(raw)-len(buf)]+binary)


def refine(cycle, cache, source, output, iterations=225):
    fit=json.loads((source/"fit.json").read_text(encoding="utf-8"))
    expected=json.loads((cycle/"cycle.json").read_text(encoding="utf-8"))["phases"]
    if fit["source_sha256"] != [p["model_sha256"] for p in expected]:
        raise ValueError("The rig and the target cycle do not share the same source poses")
    model=source/"villager-rig.glb"
    tree,data=read_glb(model)
    rot,offset=joint_frames(tree,data)
    fcount,jcount=rot.shape[:2]
    attrs=tree["meshes"][0]["primitives"][0]["attributes"]
    all_w,all_i=accessor(tree,data,attrs["WEIGHTS_0"]),accessor(tree,data,attrs["JOINTS_0"])
    vertex,normal,tri,uv,image=read_mesh(model)
    v,first,inverse=np.unique(vertex.round(6),axis=0,return_index=True,return_inverse=True)
    colors=image[np.rint(uv[:,1]*(image.shape[0]-1)).astype(int),np.rint(uv[:,0]*(image.shape[1]-1)).astype(int)]
    color=np.stack([np.bincount(inverse,weights=channel)/np.bincount(inverse) for channel in colors.T],axis=1)/255
    weights=np.zeros((len(v),jcount),np.float32)
    np.put_along_axis(weights,all_i[first],all_w[first],axis=1)
    t=inverse[tri]
    edges=np.unique(np.sort(np.concatenate([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]),axis=1),axis=0)
    edges=edges[edges[:,0]!=edges[:,1]]
    both=np.vstack((edges,edges[:,::-1]))
    lengths=np.linalg.norm(v[both[:,0]]-v[both[:,1]],axis=1).clip(.003)
    graph=sparse.csr_matrix((1/lengths,both.T),shape=(len(v),len(v)))
    graph=sparse.diags(1/np.asarray(graph.sum(axis=1)).ravel().clip(1e-6))@graph
    diffused=weights.copy()
    for _ in range(32):
        diffused=.35*diffused+.65*(graph@diffused)
    candidates=np.argsort(weights+.75*diffused,axis=1)[:,-8:][:,::-1].copy()
    base=np.take_along_axis(.62*weights+.38*diffused,candidates,axis=1)
    allowed=base>4e-6
    base=np.where(allowed,base+.0015,0)
    base/=base.sum(axis=1,keepdims=True)
    def gpu(a):
        return torch.as_tensor(np.asarray(a),dtype=torch.float32,device="cuda")
    blend_start=gpu(base)
    mask=torch.as_tensor(allowed,device="cuda")
    ids=torch.as_tensor(candidates,device="cuda")
    rotations=gpu(rot)
    sample_pos=[]
    for rr,oo in zip(rot,offset):
        sample_pos.append(np.einsum("vkij,vj->vki",rr[candidates],v)+oo[candidates])
    moving=gpu(np.stack(sample_pos))
    del sample_pos
    fields=gpu(np.load(cache/"fields.npy",mmap_mode="c"))[:,None]*QUANTIZATION
    observed=np.load(cache/"surfaces.npz")
    origin=gpu(observed["field_origin"])
    extent=(gpu(fields.shape[2:])-1)*float(observed["field_pitch"])
    target=observed["points"][:,:18000]
    target_rgb=observed["colors"][:,:18000].astype(np.float32)/255
    # Colour separates the blue garment from the bare legs around their moving boundary.
    def feature(c):
        blue=np.clip((c[...,2:3]-np.maximum(c[...,:1],c[...,1:2]))*6,0,1)
        return np.concatenate((.055*c,.080*blue),axis=-1)
    source_feature=feature(color).astype(np.float32)
    target_tree=[cKDTree(np.hstack((p,fc))) for p,fc in zip(target,feature(target_rgb))]
    vertex_index=torch.arange(len(v),device="cuda")[:,None]
    edge=torch.as_tensor(edges,device="cuda")
    edge_vec=gpu(v[edges[:,1]]-v[edges[:,0]])
    edge_len=edge_vec.norm(dim=-1).clamp_min(.009)
    lap=sparse.eye(len(v),dtype=np.float32)-graph
    base_lap=gpu(lap@v)
    lap=lap.tocoo()
    lap_op=torch.sparse_coo_tensor(np.array([lap.row,lap.col]),gpu(lap.data),lap.shape,device="cuda").coalesce()
    logits=torch.nn.Parameter(torch.log(blend_start.clamp_min(1e-8)))
    opt=torch.optim.Adam([logits],lr=.095)
    rng=np.random.default_rng(7633)
    nearest=None

    def blend():
        return torch.softmax(logits.masked_fill(~mask,-30),dim=1)*mask

    history=[]
    for step in range(iterations+1):
        if step==int(iterations*.68):
            with torch.no_grad():
                keep=torch.topk(blend(),4,dim=1).indices
                mask=mask & torch.zeros_like(mask).scatter_(1,keep,True)
            opt.param_groups[0]["lr"]=.045
        w=blend()
        if nearest is None or step in (iterations//3,2*iterations//3):
            with torch.no_grad():
                near=[]
                for f in range(fcount):
                    p=(moving[f]*w[:,:,None]).sum(dim=1).cpu().numpy()
                    match=target_tree[f].query(np.hstack((p,source_feature)))[1]
                    near.append(target[f,match])
                nearest=gpu(np.stack(near))
        subset=torch.as_tensor(rng.choice(fcount,9,replace=False),device="cuda")
        pos=(moving[subset]*w[None,:,:,None]).sum(dim=2)
        grid=((pos-origin)/extent*2-1).flip((-1,)).reshape(len(subset),1,1,-1,3)
        dist=F.grid_sample(fields[subset],grid,padding_mode="border",align_corners=True).reshape(len(subset),-1)
        geometry=F.smooth_l1_loss(dist*100,torch.zeros_like(dist),beta=.60)
        appearance=F.smooth_l1_loss(pos*100,nearest[subset]*100,beta=.90)
        full=torch.zeros((len(v),jcount),device="cuda").scatter_add(1,ids,w)
        local_rot=(full@rotations[subset].reshape(len(subset),jcount,9)).reshape(len(subset),len(v),3,3)
        left,right=edge[:,0],edge[:,1]
        actual=pos[:,right]-pos[:,left]
        expected=.5*((local_rot[:,right]+local_rot[:,left])@edge_vec[None,:,:,None]).squeeze(-1)
        strain=((actual-expected)/edge_len[None,:,None]).square().sum(dim=-1)
        curves=torch.sparse.mm(lap_op,pos.permute(1,0,2).reshape(len(v),-1)).reshape(len(v),len(subset),3).transpose(0,1)
        lap_error=(curves-(local_rot@base_lap[None,:,:,None]).squeeze(-1))*100
        loss=(geometry+.65*appearance+1.50*strain.mean()+1.65*lap_error.square().mean()
              +.12*(w-blend_start).square().sum(dim=1).mean())
        if step%50==0 or step==iterations:
            print(f"Skin weights {step}: field {float(dist.detach().abs().mean()*1000):.2f} mm, "
                  f"edge strain {float(strain.detach().mean()):.3f}",flush=True)
            history.append([step,float(dist.detach().abs().mean()*1000),float(strain.detach().mean())])
        if step<iterations:
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        w,k=torch.topk(blend(),4,dim=1)
        i=ids[vertex_index,k].cpu().numpy().astype(np.uint8)
        w=(w/w.sum(dim=1,keepdim=True)).cpu().numpy()
    output.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        glb=Path(tmp)/model.name
        write_weights(model,glb,i[inverse],w[inverse])
        glb.replace(output/model.name)
    fit["weight_fit"]=history
    fit["glb_sha256"]=hashlib.sha256((output/model.name).read_bytes()).hexdigest()
    (output/"fit.json").write_text(json.dumps(fit,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cycle",type=Path)
    parser.add_argument("cache",type=Path)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    refine(args.cycle,args.cache,args.source,args.output)
