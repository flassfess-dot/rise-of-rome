"""Bake one colour atlas for the moving skin from registered game views across the walk."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import torch
from torch.nn import functional as F

from orbit import Orbit
from rig_gltf import accessor, read_glb, read_mesh, save_glb
from rig_weights import joint_frames
from texture import atlas_lookup


def replace_image(source, destination, image):
    tree, binary=read_glb(source)
    entry,=tree["images"]
    stream=BytesIO()
    image.save(stream,format="PNG")
    new=bytearray()
    for i,view in enumerate(tree["bufferViews"]):
        old=view.get("byteOffset",0)
        data=stream.getvalue() if i==entry["bufferView"] else binary[old:old+view["byteLength"]]
        view.update(byteOffset=len(new),byteLength=len(data))
        new.extend(data)
        new.extend(bytes((-len(new))%4))
    save_glb(tree,new,destination)


@torch.inference_mode()
def bake_shared(cycle, cache, source, output):
    input_info=json.loads((cycle/"cycle-input.json").read_text(encoding="utf-8"))
    cfg=json.loads((cycle/"cycle.json").read_text(encoding="utf-8"))
    fit=json.loads((source/"fit.json").read_text(encoding="utf-8"))
    orbit=Orbit(**input_info["preset"])
    model=source/"villager-rig.glb"
    tree,binary=read_glb(model)
    attr=tree["meshes"][0]["primitives"][0]["attributes"]
    weights=accessor(tree,binary,attr["WEIGHTS_0"]).copy()
    ids=accessor(tree,binary,attr["JOINTS_0"]).copy()
    rot,offset=joint_frames(tree,binary)
    verts,_,faces,uv,image=read_mesh(model)
    v,first,inverse=np.unique(verts.round(6),axis=0,return_index=True,return_inverse=True)
    f=inverse[faces]
    material_uv=uv.copy()
    material_uv[:,1]=1-material_uv[:,1]
    y,x,tri,bary=atlas_lookup(material_uv,faces,image.shape[0])
    def gpu(value,dtype=torch.float32):
        return torch.as_tensor(np.asarray(value),device="cuda",dtype=dtype)
    weights=gpu(weights[first])
    ids=gpu(ids[first],torch.long)
    vt=gpu(v)
    ft=gpu(f,torch.long)
    tid=gpu(inverse[tri],torch.long)
    bary=gpu(bary)[:,:,None]
    bases=gpu(np.stack([orbit.basis(i,cfg["elevation"]) for i in range(orbit.directions)]))
    samples=np.load(cache/"surfaces.npz")["points"]
    estimates=[]; strengths=[]
    size=orbit.canvas_size
    anchor=gpu(orbit.anchor)
    def populate(depth_map, screen):
        ij=(screen[:,:2]+anchor).round().long().clamp(0,size-1)
        depth_map.scatter_reduce_(0,ij[:,1]*size+ij[:,0],screen[:,2],reduce="amax",include_self=True)

    for phase in range(len(rot)):
        rr,oo=gpu(rot[phase]),gpu(offset[phase])
        moved=((rr[ids]@vt[:,None,:,None]).squeeze(-1)+oo[ids])
        moved=(moved*weights[:,:,None]).sum(dim=1)
        tris=moved[ft]
        area=torch.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0],dim=1)
        normals=torch.zeros_like(moved)
        for corner in range(3):
            normals.index_add_(0,ft[:,corner],area)
        normal=F.normalize((F.normalize(normals,dim=1)[tid]*bary).sum(dim=1),dim=1)
        points=(moved[tid]*bary).sum(dim=1)/orbit.meters_per_pixel
        targets=gpu(samples[phase])/orbit.meters_per_pixel
        colors=torch.zeros_like(points)
        total=torch.zeros(len(points),device="cuda")
        for i,basis in enumerate(bases):
            screen=points@basis.T
            depth=torch.full((size*size,),-1e4,device="cuda")
            populate(depth,targets@basis.T)
            populate(depth,screen)
            near=F.max_pool2d(depth.reshape(1,1,size,size),3,1,1)
            ij=(screen[:,:2]+anchor).round().long().clamp(0,size-1)
            visible=torch.exp(-(near[0,0,ij[:,1],ij[:,0]]-screen[:,2]-2.3).clamp(0,30))
            facing=(normal@basis[2]).clamp_min(0)
            grid=((screen[:,:2]+anchor+.5)*(2/size)-1).reshape(1,1,-1,2)
            with Image.open(cycle/"phases"/f"{phase:02}"/"views_x4"/f"{i:02}.png") as im:
                source_rgba=gpu(np.asarray(im,dtype=np.float32)).permute(2,0,1)[None]
            rgba=F.grid_sample(source_rgba,grid,padding_mode="zeros",align_corners=False)[0,:,0].T
            valid=((rgba[:,3]-237)/16).clamp(0,1)
            weight=facing.pow(5)*visible*valid
            total+=weight
            colors+=rgba[:,:3]*weight[:,None]
        estimates.append((colors/total.clamp_min(1e-8)[:,None]).clamp(0,255).round().byte().cpu().numpy())
        strengths.append((total*100).clamp(0,255).byte().cpu().numpy())
        if phase%10==0:
            print(f"Projected atlas for phase {phase+1}/{len(rot)}",flush=True)
    observed=np.stack(estimates)
    quality=np.stack(strengths)
    result=image.copy()
    for start in range(0,len(x),16384):
        part=slice(start,start+16384)
        base=image[y[part],x[part]].astype(np.float32)
        colors=observed[:,part].astype(np.float32)
        conf=np.minimum(1,quality[:,part].astype(np.float32)/45)
        # Fill unobserved chart samples with the bind colour for a stable median.
        median=np.median(np.where(conf[:,:,None]>.09,colors,base[None]),axis=0)
        deviation=np.mean((colors-median[None])**2,axis=2)
        w=conf/(1+deviation/(17**2))**2
        support=w.sum(axis=0)
        average=(colors*w[:,:,None]).sum(axis=0)/support.clip(1e-6)[:,None]
        amount=(.70*np.minimum(1,support/(len(rot)*.28)))[:,None]
        result[y[part],x[part]]=np.rint((1-amount)*base+amount*average).clip(0,255).astype(np.uint8)
    valid=np.zeros(image.shape[:2],bool)
    valid[y,x]=True
    distance,nearest=ndi.distance_transform_edt(~valid,return_indices=True)
    padding=(distance>0)&(distance<=9)
    result[padding]=result[nearest[0][padding],nearest[1][padding]]
    output.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=output) as tmp:
        glb=Path(tmp)/model.name
        replace_image(model,glb,Image.fromarray(result))
        glb.replace(output/model.name)
    fit["shared_texture"]={"phases":len(rot),"views_per_phase":orbit.directions,"size":list(image.shape[:2])}
    fit["glb_sha256"]=hashlib.sha256((output/model.name).read_bytes()).hexdigest()
    (output/"fit.json").write_text(json.dumps(fit,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cycle",type=Path)
    parser.add_argument("cache",type=Path)
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    bake_shared(args.cycle,args.cache,args.source,args.output)
