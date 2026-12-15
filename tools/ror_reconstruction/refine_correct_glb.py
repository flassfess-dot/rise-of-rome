"""Bounded pose corrections on a single existing glTF skin, applied before skinning."""
import numpy as np


def append_array(tree,binary,values,kind):
    data=np.ascontiguousarray(values,dtype="<f4")
    view={"buffer":0,"byteOffset":len(binary),"byteLength":data.nbytes}
    item={"componentType":5126,"bufferView":len(tree["bufferViews"]),"type":kind,"count":len(data)}
    if kind=="VEC3":
        view["target"]=34962
        item.update(min=data.min(0).tolist(),max=data.max(0).tolist())
    tree["bufferViews"].append(view)
    tree["accessors"].append(item)
    binary.extend(data.tobytes())
    return len(tree["accessors"])-1


def write_shapes(source,target,scale,body,shapes,weights):
    from scipy.spatial import cKDTree
    from rig_gltf import TO_GLTF,accessor,read_glb,save_glb
    tree,raw=read_glb(source)
    binary=bytearray(raw)
    mesh,=tree["meshes"]
    part,=mesh["primitives"]
    clip,=tree["animations"]
    owner,=[i for i,n in enumerate(tree["nodes"]) if n.get("mesh")==0 and n.get("skin")==0]
    if "targets" in part or "TANGENT" in part["attributes"]:raise ValueError("Expected the original skinned mesh")
    timeline=clip["samplers"][0]["input"]
    if len(accessor(tree,raw,timeline))!=len(weights)+1:raise ValueError("Animation duration changed")
    if (weights.shape[1]!=len(shapes) or not np.isfinite(shapes).all() or
            not np.allclose(weights.sum(1),1) or weights.min()<0 or
            np.linalg.norm(shapes,axis=-1).max()>1.00001):
        raise ValueError("Invalid corrective surface")
    pos=accessor(tree,raw,part["attributes"]["POSITION"])@TO_GLTF
    dist,ids=cKDTree(body.vertices).query(pos/scale)
    if dist.max()>.0004 or len(np.unique(ids))!=len(body.vertices):raise ValueError("UV seam mismatch")
    initial=accessor(tree,raw,part["attributes"]["NORMAL"])
    part["targets"]=[]
    mesh["weights"]=[0.]*len(shapes)
    mesh.setdefault("extras",{})["targetNames"]=[f"Correction.{i:02}" for i in range(len(shapes))]
    for delta in shapes:
        shape=body.copy()
        shape.vertices=body.vertices+delta
        change=shape.vertex_normals[ids]@TO_GLTF.T-initial
        part["targets"].append(dict(
            POSITION=append_array(tree,binary,delta[ids]@TO_GLTF.T*scale,"VEC3"),
            NORMAL=append_array(tree,binary,change,"VEC3")))
    stream=append_array(tree,binary,np.vstack((weights,weights[0])).ravel(),"SCALAR")
    clip["channels"].append(dict(sampler=len(clip["samplers"]),target=dict(node=owner,path="weights")))
    clip["samplers"].append(dict(input=timeline,output=stream,interpolation="LINEAR"))
    save_glb(tree,binary,target)


def animated_input(tree,data,vertices,count):
    """Read the actual corrective channel. glTF uses additive, pre-skin offsets."""
    from rig_gltf import TO_GLTF,accessor
    mesh,=tree["meshes"]
    part,=mesh["primitives"]
    targets=part.get("targets",[])
    if not targets:return np.broadcast_to(vertices,(count,*vertices.shape))
    clip,=tree["animations"]
    channel,=[c for c in clip["channels"] if c["target"]["path"]=="weights"]
    owner=tree["nodes"][channel["target"]["node"]]
    stream=clip["samplers"][channel["sampler"]]
    if (owner.get("mesh")!=0 or owner.get("skin")!=0 or
            stream.get("interpolation","LINEAR")!="LINEAR" or
            stream["input"]!=clip["samplers"][0]["input"]):
        raise ValueError("Unsupported corrective timeline")
    weights=accessor(tree,data,stream["output"]).reshape(count+1,len(targets))
    if (not np.array_equal(weights[0],weights[-1]) or not np.allclose(weights.sum(1),1.,atol=1.e-6)
            or weights.min()<0. or np.any(mesh["weights"])):
        raise ValueError("Invalid cyclic corrective weights")
    delta=np.stack([accessor(tree,data,attr["POSITION"]) for attr in targets])
    combined=weights[:-1]@delta.reshape(len(targets),-1)
    return vertices+(combined.reshape(count,len(vertices),3)@TO_GLTF.astype(np.float32))


class ReplayCheck:
    """Compare shape weights at all Blender samples, including the closing time."""
    def __init__(self,src,mesh,rest,period,steps):
        from mathutils.kdtree import KDTree
        with np.load(src/"correction.npz") as data:
            self.keys=data["points"]
            self.w=data["weights"]
            base=data["base"]
            self.scale=float(data["scale"])
        if self.keys.shape!=(period,len(base),3) or self.w.shape[0]!=period:
            raise ValueError("Mismatched corrective reference")
        self.steps=steps
        self.mesh=mesh
        self.maximum=0.
        self.weight_error=0.
        self.frames=0
        self.expected=len(self.w)*steps+1
        tree=KDTree(len(base))
        for i,v in enumerate(base*self.scale):tree.insert(v,i)
        tree.balance()
        indices=[]
        for point in rest:
            _,i,gap=tree.find(point)
            if gap>.0005*self.scale:raise ValueError("Corrective reference is not this GLB")
            indices.append(i)
        if len(set(indices))!=len(base):raise ValueError("Missing vertices")
        self.indices=np.array(indices)
        blocks=mesh.data.shape_keys.key_blocks
        self.names=[f"Correction.{i:02}" for i in range(self.w.shape[1])]
        if len(blocks)!=len(self.names)+1 or any(n not in blocks for n in self.names):
            raise ValueError("Missing corrective controls")

    def sample(self,k,points):
        n=len(self.w)
        i=(k//self.steps)%n
        u=k%self.steps/self.steps
        expected=self.w[i]*(1-u)+self.w[(i+1)%n]*u
        blocks=self.mesh.data.shape_keys.key_blocks
        got=np.array([blocks[name].value for name in self.names])
        error=float(abs(got-expected).max())
        if not error<=.0002:raise ValueError(f"Incorrect interpolation at {k}: {error}")
        self.weight_error=max(self.weight_error,error)
        if not u:
            gap=np.linalg.norm(points/self.scale-self.keys[i,self.indices],axis=1)
            if not gap.max()<=.008:raise ValueError(f"Wrong Blender pose at {k}: {gap.max()} pixels")
            self.maximum=max(self.maximum,float(gap.max()))
        self.frames+=1

    def result(self):
        if self.frames!=self.expected:raise ValueError("Incomplete corrective replay")
        return dict(frames=self.frames,targets=len(self.names),position_error_px=self.maximum,weight_error=self.weight_error)
