"""Rotate the carriage around the wheel axle in a single existing glTF channel pair."""
import numpy as np
from scipy.spatial.transform import Rotation
from rig_gltf import TO_GLTF,read_glb,save_glb,accessor,joint_frames


def orientation(angle):
    return Rotation.from_rotvec(np.asarray(angle)[:,None]*[1.,0.,0.]).as_matrix()


def carry(world,position,pivot,angle):
    r=orientation(angle)
    return r@world,pivot+(r@(position-pivot)[...,None])[...,0]


def channel_ids(tree):
    clip,=tree["animations"]
    frame,=[j for j in tree["skins"][0]["joints"] if tree["nodes"][j]["name"]=="Detail.Frame"]
    if tree["nodes"][frame].get("children"):raise ValueError("Check frame dependencies")
    root,=[j for j,node in enumerate(tree["nodes"]) if frame in node.get("children",[])]
    if root!=tree["skins"][0]["joints"][0]:raise ValueError("Unexpected frame parent")
    def channels(j):
        values={}
        for ch in clip["channels"]:
            if ch["target"]["node"]!=j:continue
            sampler=clip["samplers"][ch["sampler"]]
            if sampler.get("interpolation","LINEAR")!="LINEAR":raise ValueError("Unsupported channel")
            values[ch["target"]["path"]]=sampler["output"]
        if set(values)!={"rotation","translation"}:raise ValueError("Missing animated transform")
        return values
    targets=channels(frame)
    for stream in targets.values():
        users=[c for c in clip["channels"] if clip["samplers"][c["sampler"]]["output"]==stream]
        if len(users)!=1:raise ValueError("Shared animation channel")
    return targets,channels(root)


def local_transform(rot,pos,root_r,root_p,pivot,angle):
    pre=root_r.transpose(0,2,1)
    q=TO_GLTF@orientation(angle)@TO_GLTF.T
    result=pre@q@root_r
    old=root_p+(root_r@pos[...,None])[...,0]
    new=pivot+(q@(old-pivot)[...,None])[...,0]
    return result@rot,(pre@(new-root_p)[...,None])[...,0]


def animate(source,target,angle,pivot,scale):
    tree,buf=read_glb(source)
    raw=bytearray(buf)
    moving,root=channel_ids(tree)
    def stream(group,key):
        block=accessor(tree,raw,group[key])
        if len(block)!=len(angle)+1:raise ValueError("Frame count mismatch")
        if "min" in tree["accessors"][group[key]]:raise ValueError("Unexpected channel bounds")
        return block
    r=stream(moving,"rotation")
    p=stream(moving,"translation")
    parent=Rotation.from_quat(stream(root,"rotation")[:-1]).as_matrix()
    current=Rotation.from_quat(r[:-1]).as_matrix()
    shift=stream(root,"translation")[:-1].astype(float)
    rr,pp=local_transform(current,p[:-1],parent,shift,pivot@TO_GLTF.T*scale,angle)
    quat=Rotation.from_matrix(rr).as_quat()
    quat[(quat*r[:-1]).sum(1)<0]*=-1.
    r[:-1]=quat
    p[:-1]=pp
    r[-1],p[-1]=r[0],p[0]
    if (r[:-1]*r[1:]).sum(1).min()<=0:raise ValueError("Wrong rotation arc")
    save_glb(tree,raw,target)
    after,out=read_glb(target)
    if tree!=after:raise ValueError("Unexpected metadata change")
    for j in range(len(tree["accessors"])):
        if j not in moving.values() and not np.array_equal(accessor(tree,buf,j),accessor(after,out,j)):
            raise ValueError(f"Unrelated accessor {j} changed")
    a,b=joint_frames(tree,buf)
    x,y=joint_frames(after,out)
    ix,=[i for i,j in enumerate(tree["skins"][0]["joints"]) if tree["nodes"][j]["name"]=="Detail.Frame"]
    rest=np.arange(a.shape[1])!=ix
    if not np.array_equal(a[:,rest],x[:,rest]) or not np.array_equal(b[:,rest],y[:,rest]):
        raise ValueError("Another joint moved")
    rot,pos=carry(a[:,ix],b[:,ix]/scale,pivot,angle)
    error=max(np.max(abs(x[:,ix]-rot)),np.max(abs(y[:,ix]/scale-pos)))
    if error>.0003:raise ValueError("Frame transform mismatched")
    return float(error)