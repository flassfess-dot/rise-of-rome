"""Write single-skin pilot clips and reproject game colours onto the surface."""
from copy import deepcopy
import numpy as np
from night_review import playback
from refine_color import projected_samples,refine,replace_atlas
from refine_correct_glb import append_array
from refine_pilot_mesh import SCALE,pilotpath
from refine_tail_glb import put
from rig_gltf import read_glb,save_glb,accessor,TO_GLTF


def texture_space(uv,rgb):
    h,w=rgb.shape[:2]
    side=max(w,h)
    coords=uv.copy()
    coords*=np.array([w-1,h-1])/(side-1)
    return coords,np.pad(rgb,((0,side-h),(0,side-w),(0,0)),mode="edge")


def mesh_payload(src,mesh,sk,split,tri,uv):
    reference,data=read_glb(src)
    tree=deepcopy(reference)
    item,=tree["meshes"]
    part,=item["primitives"]
    if "targets" in part:raise ValueError("Expected the original pilot")
    normals=mesh.vertex_normals[split]@TO_GLTF.T
    pos=mesh.vertices[split]@TO_GLTF.T*SCALE
    streams=dict(POSITION=pos,NORMAL=normals,TEXCOORD_0=uv,
                 JOINTS_0=np.where(sk.weights[split]>0.,sk.ids[split],0),
                 WEIGHTS_0=sk.weights[split])
    if set(streams)!=set(part["attributes"]):raise ValueError("Check surface attributes")
    replace={part["indices"]:tri.reshape(-1,1)}
    replace.update({index:streams[key] for key,index in part["attributes"].items()})
    out=put(tree,data,replace)
    for i in range(len(reference["accessors"])):
        if i not in replace and not np.array_equal(accessor(reference,data,i),accessor(tree,out,i)):
            raise ValueError("Changed a skeleton or animation channel")
    return tree,out,normals


def encode(src,target,mesh,sk,split,tri,uv,shape):
    if (shape.shape!=(len(sk.world),len(mesh.vertices),3) or
            not np.isfinite(shape).all() or not np.array_equal(split[tri],mesh.faces)):
        raise ValueError("Invalid correction or UV correspondence")
    tree,out,normals=mesh_payload(src,mesh,sk,split,tri,uv)
    item,=tree["meshes"]
    part,=item["primitives"]
    clip,=tree["animations"]
    owner,=[i for i,n in enumerate(tree["nodes"]) if n.get("mesh")==0 and n.get("skin")==0]
    timeline=clip["samplers"][0]["input"]
    if len(accessor(tree,out,timeline))!=len(shape)+1:raise ValueError("Timeline mismatch")
    part["targets"]=[]
    item["weights"]=[0.]*len(shape)
    item.setdefault("extras",{})["targetNames"]=[f"Correction.{i:02}" for i in range(len(shape))]
    for delta in shape:
        deformed=mesh.copy()
        deformed.vertices=mesh.vertices+delta
        change=deformed.vertex_normals[split]@TO_GLTF.T-normals
        part["targets"].append(dict(
            POSITION=append_array(tree,out,delta[split]@TO_GLTF.T*SCALE,"VEC3"),
            NORMAL=append_array(tree,out,change,"VEC3")))
    weights=np.eye(len(shape),dtype=np.float32)
    stream=append_array(tree,out,np.vstack((weights,weights[0])).ravel(),"SCALAR")
    clip["channels"].append(dict(sampler=len(clip["samplers"]),target=dict(node=owner,path="weights")))
    clip["samplers"].append(dict(input=timeline,output=stream,interpolation="LINEAR"))
    save_glb(tree,out,target)


def bake(seq,angle,folder,mesh,sk,split,tri,uv,image,shape,points):
    src=pilotpath(seq.unit.name)
    staged=folder/"surface.glb"
    final=folder/"walk.glb"
    coords,atlas=texture_space(uv,image)
    encode(src,staged,mesh,sk,split,tri,coords,shape)
    count=seq.period*32*seq.orbit.canvas_size**2
    if seq.unit.name=="priest":
        from night_worker import save
        from refine_contours import gpu
        from refine_robe_linen import weave,measure,quality
        # The source texture is rectangular. Evaluate the exact GLB positions
        # with the padded square and matching UVs, including wraparound motion.
        replace_atlas(staged,staged,atlas)
        xyz,faces,tex,_,_=playback(staged)
        rays,_,links=projected_samples(seq,angle,xyz,faces,tex,atlas,seq.period,count,temporal=True)
        colours,seams=weave(atlas,rays,split,tri,coords)
        info=measure(gpu(colours),rays,links)
        quality(info,seams)
        save(folder/"linen.json",dict(after=info,seams=seams))
        method="linen"
    else:
        rays,_=projected_samples(seq,angle,(points[:,split]*SCALE).astype(np.float32),tri,coords,
                                 atlas,seq.period,count)
        colours=refine(atlas,rays,passes=32,anchor=.045,diffusion=.08,robust_floor=3.0)
        method="refine"
    replace_atlas(staged,final,colours)
    data=playback(final)
    if not np.array_equal(data[1],tri) or not np.array_equal(data[2],coords):
        raise ValueError("Changed face or atlas indices")
    gap=float(np.linalg.norm(data[0]/SCALE-points[:,split],axis=2).max())
    if not gap<.0005:raise ValueError(f"Different skin pose {gap}")
    return data,dict(method=method,rays=len(rays),size=len(atlas),replay_px=gap)