"""Export one UV atlas, one skin, explicit left arm links and a rigid shield joint."""
import subprocess
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation

from audit_export import validate
from night_worker import BLENDER, VALIDATOR, sha
from night_review import playback
from refine_shield_fit import OUT, SOURCE, DIGEST
from refine_shield_geometry import unit
from rig_gltf import read_glb,save_glb,accessor,joint_frames,TO_GLTF,TYPES

NAMES=["UpperArm.Shield.L","Forearm.Shield.L","Hand.Grip.L","Shield.L"]


def build(source=SOURCE,folder=OUT,digest=DIGEST,names=NAMES):
    if sha(source)!=digest:
        raise ValueError("Wrong baseline")
    tree,raw=read_glb(source)
    part=np.load(folder/"parts.npz")
    pose=np.load(folder/"posed.npz")
    seams=np.load(folder/"uv.npz")
    v,f=pose["rest"],part["f"]
    ids,tri,uv=seams["ids"],seams["f"],seams["uv"]
    if not np.array_equal(ids[tri],f):
        raise ValueError("Changed texture topology")
    q=pose["q"]
    rots,trans=pose["rots"],pose["trans"]
    pivots,centre=pose["pivots"],pose["centres"]
    clip,=tree["animations"]
    mesh,=tree["meshes"]
    prim,=mesh["primitives"]
    sk,=tree["skins"]
    nj=len(sk["joints"])
    attr=prim["attributes"]
    timeline=clip["samplers"][0]["input"]
    clock=accessor(tree,raw,timeline)
    if len(clock)!=len(q)+1 or not np.allclose(np.diff(clock[:,0]),clock[1,0],atol=1.e-6):
        raise ValueError("Unsupported timing")
    wchan,=[c for c in clip["channels"] if c["target"]["path"]=="weights"]
    values=accessor(tree,raw,clip["samplers"][wchan["sampler"]]["output"]).reshape(len(q)+1,-1)
    if len(prim["targets"])>len(q) or not np.array_equal(values[0],values[-1]):
        raise ValueError("Invalid input shape keys")
    if len(prim["targets"])!=len(q) or not np.array_equal(values[:-1],np.eye(len(q))):
        # Expand reduced, mixed correctives to one exact pre-skin residual per key.
        # All original joint channels and times are retained.
        while len(prim["targets"])<len(q):
            target={}
            for key,idx in prim["targets"][0].items():
                meta=dict(tree["accessors"][idx])
                meta["bufferView"]=len(tree["bufferViews"])
                tree["bufferViews"].append({"buffer":0,"target":34962})
                target[key]=len(tree["accessors"])
                tree["accessors"].append(meta)
            prim["targets"].append(target)
        mesh["weights"]=[0.]*len(q)
        mesh.setdefault("extras",{})["targetNames"]=[f"Correction.{i:02}" for i in range(len(q))]
        values=np.eye(len(q))[np.arange(len(q)+1)%len(q)]
    R,T=joint_frames(tree,raw)
    R=np.concatenate((R,rots),axis=1)
    T=np.concatenate((T,trans),axis=1)
    bone=pose["bone"]
    j=pose["nearest"]
    joints=accessor(tree,raw,attr["JOINTS_0"])[j].copy()
    weights=accessor(tree,raw,attr["WEIGHTS_0"])[j].copy()
    # Nearby added triangles use one driver, with no transfer across the grip.
    seam=pose["near"]<.026
    keep=(bone>=0)|seam
    joints[keep]=0
    weights[keep]=[1,0,0,0]
    joints[bone>=0,0]=nj+bone[bone>=0]
    # Replace the source buffers by ID to preserve animation and discard stale geometry.
    changed={tree["images"][0]["bufferView"]:(folder/"atlas.png").read_bytes()}
    def put(index,array):
        acc=tree["accessors"][index]
        data=np.ascontiguousarray(array,dtype=TYPES[acc["componentType"]]).reshape(len(array),-1)
        if not np.isfinite(data).all():raise ValueError(index)
        acc["count"]=len(data)
        if "min" in acc:
            acc.update(min=data.min(0).tolist(),max=data.max(0).tolist())
        changed[acc["bufferView"]]=data.tobytes()
    put(clip["samplers"][wchan["sampler"]]["output"],values.ravel())
    def channel(node,key,arr,kind):
        values=np.concatenate((arr,arr[:1]))
        if key=="rotation":
            for k in range(1,len(values)):
                if np.dot(values[k-1],values[k])<0:values[k]*=-1
        idx=len(tree["accessors"])
        tree["accessors"].append(dict(bufferView=len(tree["bufferViews"]),componentType=5126,type=kind))
        tree["bufferViews"].append({"buffer":0})
        put(idx,values)
        clip["channels"].append(dict(sampler=len(clip["samplers"]),target=dict(node=node,path=key)))
        clip["samplers"].append(dict(input=timeline,output=idx,interpolation="LINEAR"))
    inverse=accessor(tree,raw,sk["inverseBindMatrices"]).reshape(-1,4,4).transpose(0,2,1)
    root=np.linalg.inv(inverse[0])
    if not np.allclose(root[:3,:3],np.eye(3)):
        raise ValueError("Unexpected root orientation")
    bind=root[:3,3]@TO_GLTF
    parent=sk["joints"][0]
    orientation=R[:,0]
    origin=orientation@bind+T[:,0]
    extra=np.tile(np.eye(4),(4,1,1))
    for k,name in enumerate(names):
        node=len(tree["nodes"])
        tree["nodes"][parent].setdefault("children",[]).append(node)
        tree["nodes"].append(dict(name=name,rotation=[0.,0.,0.,1.],translation=((pivots[k]-bind)@TO_GLTF.T).tolist(),
                                  extras=dict(length_m=[.19,.18,.072,.16][k])))
        sk["joints"].append(node)
        rel=orientation.transpose(0,2,1)
        channel(node,"translation",np.einsum("fij,fj->fi",rel,centre[:,k]-origin)@TO_GLTF.T,"VEC3")
        channel(node,"rotation",Rotation.from_matrix(TO_GLTF@rel@rots[:,k]@TO_GLTF.T).as_quat(),"VEC4")
        parent,bind,orientation,origin=node,pivots[k],rots[:,k],centre[:,k]
        extra[k,:3,3]=-TO_GLTF@pivots[k]
    put(sk["inverseBindMatrices"],np.concatenate((inverse,extra)).transpose(0,2,1))
    put(prim["indices"],tri.ravel())
    put(attr["POSITION"],v[ids]@TO_GLTF.T)
    put(attr["TEXCOORD_0"],uv)
    put(attr["JOINTS_0"],joints[ids])
    put(attr["WEIGHTS_0"],weights[ids])
    def normals(x):
        a,b,c=x[f].transpose(1,0,2)
        fn=np.cross(b-a,c-a)
        result=np.zeros_like(x)
        for corner in f.T:np.add.at(result,corner,fn)
        return unit(result)
    n=normals(v)
    put(attr["NORMAL"],n[ids]@TO_GLTF.T)
    for k,morph in enumerate(prim["targets"]):
        r=(R[k,joints]*weights[:,:,None,None]).sum(1)
        t=(T[k,joints]*weights[:,:,None]).sum(1)
        pre=np.linalg.solve(r,(q[k]-t)[...,None])[...,0]
        pre[bone==3]=v[bone==3]
        delta=pre-v
        put(morph["POSITION"],delta[ids]@TO_GLTF.T)
        put(morph["NORMAL"],(normals(pre)-n)[ids]@TO_GLTF.T)
    binary=bytearray()
    for i,view in enumerate(tree["bufferViews"]):
        if i in changed:
            buf=changed[i]
        else:
            start=view.get("byteOffset",0)
            buf=raw[start:start+view["byteLength"]]
        view.update(byteOffset=len(binary),byteLength=len(buf))
        binary.extend(buf)
        binary.extend(b"\x00"*((-len(binary))%4))
    target=folder/"walk.glb"
    save_glb(tree,binary,target)
    np.savez(folder/"correction.npz",points=q/.011,base=v/.011,scale=.011,weights=values[:-1])
    render=playback(target)
    error=np.max(np.linalg.norm(render[0]-q[:,ids],axis=2))
    print("Maximum key replay error",error,"m",flush=True)
    if error>1.e-5:raise ValueError(error)
    validate(target,VALIDATOR,folder/"validation.json")


def verify(steps=16):
    subprocess.run([str(BLENDER),"--background","--factory-startup","--threads","6",
                    "--python-exit-code","1","--python",str(Path(__file__).with_name("night_check.py")),
                    "--",str(OUT),"30","25",str(steps)],check=True)
    r=json.loads((OUT/"geometry.json").read_bytes())
    print(r["topology"],r["loop_error_m"],r["corrective"])
    print("Crossings",sum(r["crossing_pairs"]),[(i,n) for i,n in enumerate(r["crossing_pairs"]) if n][:10])


if __name__=="__main__":
    build()
    verify()
