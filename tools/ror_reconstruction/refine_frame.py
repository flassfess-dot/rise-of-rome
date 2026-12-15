"""A common rigid support for a separate chassis, passenger and painted body."""
from dataclasses import replace
import numpy as np


def support(rig):
    if "Detail.Frame" in rig.names:
        index=rig.names.index("Detail.Frame")
        if (np.max(np.abs(rig.pos[:,index]-rig.joints[index]))>1.e-4 or
                np.max(np.abs(rig.world[:,index]-np.eye(3)))>1.e-5):raise ValueError("Invalid chassis")
        return rig,index
    j=len(rig.names)
    if j>=255:raise ValueError("Rig too large")
    v=np.array([0.,77.13,45.])
    n=len(rig.pos)
    return replace(rig,names=[*rig.names,"Detail.Frame"],parents=[*rig.parents,0],
                   joints=np.vstack([rig.joints,v]),tips=np.vstack([rig.tips,v+[0.,0.,5.]]),
                   world=np.concatenate([rig.world,np.broadcast_to(np.eye(3),(n,1,3,3))],1),
                   pos=np.concatenate([rig.pos,np.broadcast_to(v,(n,1,3))],1)),j


def append_support(path,rig,j,scale):
    from scipy.spatial.transform import Rotation
    from rig_gltf import read_glb,save_glb,accessor,TO_GLTF
    tree,buf=read_glb(path)
    skin,=tree["skins"]
    if len(skin["joints"])==len(rig.names):
        if tree["nodes"][skin["joints"][j]]["name"]!="Detail.Frame":raise ValueError("Missing chassis")
        return
    if len(skin["joints"])!=j or j!=len(rig.names)-1:raise ValueError("Skin mismatch")
    clip,=tree["animations"]
    root=skin["joints"][0]
    inv=skin["inverseBindMatrices"]
    matrices=accessor(tree,buf,inv).reshape(-1,4,4).transpose(0,2,1)
    point=rig.joints[j]@TO_GLTF.T*scale
    rest=np.eye(4)
    rest[:3,3]=point
    local=matrices[0]@rest
    ident=len(tree["nodes"])
    tree["nodes"].append(dict(name=rig.names[j],extras=dict(length_m=5.*scale),
        translation=local[:3,3].tolist(),rotation=Rotation.from_matrix(local[:3,:3]).as_quat().tolist()))
    tree["nodes"][root]["children"].append(ident)
    skin["joints"].append(ident)
    timeline=clip["samplers"][0]["input"]
    if len(accessor(tree,buf,timeline))!=len(rig.pos)+1:raise ValueError("Times mismatch")
    channels={}
    for ch in clip["channels"]:
        if ch["target"]["node"]==root:
            sam=clip["samplers"][ch["sampler"]]
            channels[ch["target"]["path"]]=accessor(tree,buf,sam["output"]).astype(float)
    r=Rotation.from_quat(channels["rotation"]).inv()
    rot=r.as_quat()
    trans=r.apply(point-channels["translation"])
    packed=bytearray(buf)
    # The first inverse-bind view is shared by the existing joints. Move it as a block.
    ib=np.concatenate([matrices,np.linalg.inv(rest)[None]],axis=0).transpose(0,2,1)
    view=tree["bufferViews"][tree["accessors"][inv]["bufferView"]]
    if view.get("byteStride") or tree["accessors"][inv].get("byteOffset",0):
        raise ValueError("Noncontiguous bind data")
    raw=np.ascontiguousarray(ib,dtype="<f4").tobytes()
    view.update(byteOffset=len(packed),byteLength=len(raw))
    tree["accessors"][inv]["count"]=len(ib)
    packed.extend(raw)
    for prop,values,kind in [("translation",trans,"VEC3"),("rotation",rot,"VEC4")]:
        data=np.ascontiguousarray(values,dtype="<f4").tobytes()
        slot=len(tree["accessors"])
        tree["accessors"].append(dict(componentType=5126,count=len(values),type=kind,bufferView=len(tree["bufferViews"])))
        tree["bufferViews"].append(dict(buffer=0,byteOffset=len(packed),byteLength=len(data)))
        packed.extend(data)
        clip["channels"].append(dict(sampler=len(clip["samplers"]),target=dict(node=ident,path=prop)))
        clip["samplers"].append(dict(input=timeline,output=slot,interpolation="LINEAR"))
    save_glb(tree,packed,path)