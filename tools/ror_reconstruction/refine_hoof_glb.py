"""Preserve original skin weights, hierarchy and bind frames when retiming one hind leg."""
import numpy as np
from scipy.spatial.transform import Rotation
from rig_gltf import TO_GLTF,read_glb,save_glb,accessor,joint_frames


LIMB=("Upper.HL","Lower.HL","Pastern.HL","Hoof.HL")


def chain_ids(skin):
    chain=np.array([skin.names.index(label) for label in LIMB])
    parents=np.array(skin.parents)
    if (parents[chain[0]]!=0 or not np.array_equal(parents[chain[1:]],chain[:-1])
            or set(np.flatnonzero(np.isin(parents,chain)))!=set(chain[1:])):
        raise ValueError("Check dependencies on the hind leg")
    return chain


def channels(tree):
    clip,=tree["animations"]
    skin,=tree["skins"]
    nodes={i:tree["nodes"][i]["name"] for i in skin["joints"]}
    out={}
    for channel in clip["channels"]:
        label=nodes.get(channel["target"]["node"])
        if label not in LIMB:continue
        sample=clip["samplers"][channel["sampler"]]
        key=(label,channel["target"]["path"])
        stream=sample["output"]
        if (sample.get("interpolation","LINEAR")!="LINEAR" or key in out
                or sum(clip["samplers"][c["sampler"]]["output"]==stream for c in clip["channels"])!=1):
            raise ValueError("Unexpected joint channel")
        out[key]=stream
    if set(out)!={(j,kind) for j in LIMB for kind in ("rotation","translation")}:
        raise ValueError("Missing animated transforms")
    return out


def retarget(source,target,skin,scale):
    chain=chain_ids(skin)
    tree,data=read_glb(source)
    raw=bytearray(data)
    ids=channels(tree)
    rig,=tree["skins"]
    if [tree["nodes"][j]["name"] for j in rig["joints"]]!=skin.names:
        raise ValueError("Joint order changed")
    # Use the actual rest basis at each end of the joint including the root.
    ib=accessor(tree,data,rig["inverseBindMatrices"]).reshape(-1,4,4).transpose(0,2,1)
    orient=TO_GLTF.T@np.linalg.inv(ib.astype(float))[:,:3,:3]
    for j in chain:
        parent=skin.parents[j]
        inverse=orient[parent].T@skin.world[:,parent].transpose(0,2,1)
        rot=inverse@skin.world[:,j]@orient[j]
        pos=(inverse@(skin.pos[:,j]-skin.pos[:,parent])[...,None])[...,0]
        for kind,values in (("rotation",Rotation.from_matrix(rot).as_quat()),("translation",pos*scale)):
            stream=ids[skin.names[j],kind]
            block=accessor(tree,raw,stream)
            if block.shape!=(len(values)+1,values.shape[1]) or "min" in tree["accessors"][stream]:
                raise ValueError("Check channel layout")
            if kind=="rotation":values[(values*block[:-1]).sum(1)<0]*=-1.
            block[:-1]=values
            block[-1]=block[0]
            if kind=="rotation" and (block[1:]*block[:-1]).sum(1).min()<=0:
                raise ValueError("Ambiguous joint rotation")
    save_glb(tree,raw,target)
    after,out=read_glb(target)
    if tree!=after:raise ValueError("Changed rig metadata")
    for j in range(len(tree["accessors"])):
        if j not in ids.values() and not np.array_equal(accessor(tree,data,j),accessor(after,out,j)):
            raise ValueError(f"Changed fixed stream {j}")
    a,b=joint_frames(tree,data)
    x,y=joint_frames(after,out)
    fixed=~np.isin(np.arange(a.shape[1]),chain)
    if not np.array_equal(a[:,fixed],x[:,fixed]) or not np.array_equal(b[:,fixed],y[:,fixed]):
        raise ValueError("Another joint moved")
    pos=y[:,chain]/scale+(x[:,chain]@skin.joints[chain,:,None])[...,0]
    error=max(np.max(abs(x[:,chain]-skin.world[:,chain])),np.max(abs(pos-skin.pos[:,chain])))
    if error>.0003:raise ValueError(f"Position mismatch {error}")
    return float(error)