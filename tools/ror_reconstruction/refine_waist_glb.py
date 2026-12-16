"""Append a declared hierarchy without resampling any existing animation channel."""
from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation

from refine_tail_glb import put
from rig_gltf import read_glb,save_glb,accessor,joint_frames,TO_GLTF


def add_stream(tree,binary,values,kind):
    values=np.ascontiguousarray(values,dtype="<f4")
    view=dict(buffer=0,byteOffset=len(binary),byteLength=values.nbytes)
    binary.extend(values.tobytes())
    tree["bufferViews"].append(view)
    tree["accessors"].append(dict(type=kind,componentType=5126,count=len(values),
                                 bufferView=len(tree["bufferViews"])-1))
    return len(tree["accessors"])-1


def extend(source,dest,sk,scale,weld,driver,*,count=8):
    tree,raw=read_glb(source)
    before=deepcopy(tree)
    skin,=tree["skins"]
    old=len(skin["joints"])
    if (len(sk.names)!=old+count or sk.names[:old]!=[tree["nodes"][j]["name"] for j in skin["joints"]]
            or len(sk.names)>255 or np.any(sk.ids[~driver]>=old)):
        raise ValueError("Check additional hierarchy")
    a=tree["meshes"][0]["primitives"][0]["attributes"]
    edits={}
    for attr,values in (("JOINTS_0",np.where(sk.weights>0.,sk.ids,0)),("WEIGHTS_0",sk.weights)):
        i=a[attr]
        prior=accessor(tree,raw,i).copy()
        prior[driver[weld]]=values[weld[driver[weld]]]
        edits[i]=prior
    ib=skin["inverseBindMatrices"]
    original=accessor(tree,raw,ib)
    rest=np.linalg.inv(original.reshape(old,4,4).transpose(0,2,1).astype(float))
    bind=np.tile(np.eye(4),(count,1,1))
    axes=sk.tips[old:]-sk.joints[old:]
    lengths=np.linalg.norm(axes,axis=1)
    y=axes/lengths[:,None]
    z=np.cross([1.,0.,0.],y)
    z/=np.linalg.norm(z,axis=1)[:,None]
    bind[:,:3,:3]=TO_GLTF@np.stack([np.cross(y,z),y,z],axis=2)
    bind[:,:3,3]=sk.joints[old:]@TO_GLTF.T*scale
    edits[ib]=np.vstack([original,np.linalg.inv(bind).transpose(0,2,1).reshape(count,16)])
    binary=put(tree,raw,edits)
    clip,=tree["animations"]
    line=next(clip["samplers"][r["sampler"]]["input"] for r in clip["channels"] if r["target"]["path"]=="rotation")
    poses=np.concatenate([rest,bind])
    orient=TO_GLTF.T@poses[:,:3,:3]
    for j in range(old,old+count):
        parent=sk.parents[j]
        local=np.linalg.solve(poses[parent],poses[j])
        idx=len(tree["nodes"])
        node=dict(name=sk.names[j],translation=local[:3,3].tolist(),extras=dict(length_m=float(lengths[j-old]*scale)),
                  rotation=Rotation.from_matrix(local[:3,:3]).as_quat().tolist())
        tree["nodes"].append(node)
        tree["nodes"][skin["joints"][parent]].setdefault("children",[]).append(idx)
        skin["joints"].append(idx)
        to_parent=orient[parent].T@sk.world[:,parent].transpose(0,2,1)
        rot=Rotation.from_matrix(to_parent@sk.world[:,j]@orient[j]).as_quat()
        trans=(to_parent@(sk.pos[:,j]-sk.pos[:,parent])[...,None])[...,0]*scale
        for kind,values,dims in (("rotation",rot,"VEC4"),("translation",trans,"VEC3")):
            data=np.vstack([values,values[0]])
            if kind=="rotation":
                for t in range(1,len(data)):
                    if data[t]@data[t-1]<0:data[t]*=-1.
            stream=add_stream(tree,binary,data,dims)
            clip["channels"].append(dict(sampler=len(clip["samplers"]),target=dict(node=idx,path=kind)))
            clip["samplers"].append(dict(input=line,output=stream,interpolation="LINEAR"))
    save_glb(tree,binary,dest)
    after,out=read_glb(dest)
    for i in range(len(before["accessors"])):
        if i not in edits and not np.array_equal(accessor(before,raw,i),accessor(after,out,i)):
            raise ValueError("Altered fixed data")
    a,b=joint_frames(before,raw)
    x,y=joint_frames(after,out)
    if not np.array_equal(a,x[:,:old]) or not np.array_equal(b,y[:,:old]):raise ValueError("Changed original animation")
    p=y[:,old:]/scale+(x[:,old:]@sk.joints[old:,:,None])[...,0]
    error=max(np.max(abs(x[:,old:]-sk.world[:,old:])),np.max(abs(p-sk.pos[:,old:])))
    if error>.0003:raise ValueError("Different joint motion "+str(error))
    return float(error)