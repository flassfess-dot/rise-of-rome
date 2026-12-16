"""Export autonomous GLBs with disjoint geometry, atlas pixels and skeletons. Assemble from disk."""
from copy import deepcopy
from io import BytesIO

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from refine_cart_publish import colour_view,span
from refine_detach import reindex
from refine_tail_glb import put
from rig_gltf import read_glb,save_glb,accessor,joint_frames


ACTORS=("horse","chariot","archer")


def owner(name,driver="archer"):
    if name in ("Horse","Horse.L","Horse.R","Harness"):return "horse"
    return driver if name=="Driver" else "chariot"


def closure(nodes,joints,used):
    parent={i:j for j,n in enumerate(nodes) for i in n.get("children",[])}
    active=set()
    for i in used:
        j=joints[i]
        while j in joints and j not in active:
            active.add(j)
            j=parent.get(j)
    return [i for i,j in enumerate(joints) if j in active]


def isolate(scene,raw,key):
    t=deepcopy(scene)
    root,=t["scenes"]
    clip,=t["animations"]
    skin,=t["skins"]
    used=set()
    select=[]
    attrs=[]
    for i,m in enumerate(t["meshes"]):
        if owner(m["name"],"driver" if key=="driver" else "archer")!=key:continue
        select.append(i)
        p,=m["primitives"]
        a=p["attributes"]
        joint=a["JOINTS_0"]
        j=accessor(scene,raw,joint)
        live=accessor(scene,raw,a["WEIGHTS_0"])>0
        used.update(map(int,np.unique(j[live])))
        attrs.append((joint,j,live))
    nodes=t["nodes"]
    joints=skin["joints"]
    keep=closure(nodes,joints,used)
    index=np.full(len(joints),-1)
    index[keep]=np.arange(len(keep))
    ib=skin["inverseBindMatrices"]
    edits={ib:accessor(scene,raw,ib)[keep]}
    for slot,j,live in attrs:
        updated=np.where(live,index[j],0)
        if updated.min()<0:raise ValueError("Missing joint")
        edits[slot]=updated
    raw=put(t,raw,edits)
    t["meshes"],mid=reindex(t["meshes"],select)
    joint_nodes=[joints[i] for i in keep]
    chosen=[i for i,n in enumerate(nodes) if i in joint_nodes or n.get("mesh") in mid or
            ("mesh" not in n and i not in joints)]
    t["nodes"],nid=reindex(nodes,chosen)
    for n in t["nodes"]:
        if "children" in n:
            kids=[nid[j] for j in n["children"] if j in nid]
            if kids:n["children"]=kids
            else:del n["children"]
        if "mesh" in n:n["mesh"]=mid[n["mesh"]]
        else:n["name"]=key+"."+n["name"]
    root.update(name=key,nodes=[nid[i] for i in root["nodes"] if i in nid])
    skin.update(name=key,skeleton=nid[skin["skeleton"]],joints=[nid[i] for i in joint_nodes])
    channels=[ch for ch in clip["channels"] if ch["target"]["node"] in nid]
    clip["samplers"],lookup=reindex(clip["samplers"],[ch["sampler"] for ch in channels])
    for ch in channels:
        ch["target"]["node"]=nid[ch["target"]["node"]]
        ch["sampler"]=lookup[ch["sampler"]]
    clip["channels"]=channels
    if sum(c["target"]["path"]=="weights" for c in channels)!=len(mid):
        raise ValueError("Lost morph animation")
    refs=[(skin,"inverseBindMatrices")]
    for sampler in clip["samplers"]:refs.extend([(sampler,"input"),(sampler,"output")])
    for m in t["meshes"]:
        p,=m["primitives"]
        refs.append((p,"indices"))
        for attr in [p["attributes"],*p["targets"]]:refs.extend((attr,k) for k in attr)
    t["accessors"],aid=reindex(t["accessors"],[d[k] for d,k in refs])
    for d,k in refs:d[k]=aid[d[k]]
    active=t["accessors"]+t["images"]
    t["bufferViews"],vid=reindex(t["bufferViews"],[e["bufferView"] for e in active])
    for e in active:e["bufferView"]=vid[e["bufferView"]]
    binary=bytearray()
    for before,after in vid.items():
        view=t["bufferViews"][after]
        a=view.get("byteOffset",0)
        content=raw[a:a+view["byteLength"]]
        view.update(byteOffset=len(binary),byteLength=len(content))
        binary.extend(content)
        binary.extend(bytes((-len(binary))%4))
    return t,binary,keep


def atlas(tree,raw,image):
    # Keep a generous border around the exact bilinear footprint. No ghost
    # rider, wheels or other actors in unused regions of a private map.
    from refine_silhouette_export import colour_mask
    size=len(image)
    mask=np.zeros(image.shape[:2],bool)
    for mesh in tree["meshes"]:
        p,=mesh["primitives"]
        uv=accessor(tree,raw,p["attributes"]["TEXCOORD_0"])
        tri=accessor(tree,raw,p["indices"]).reshape(-1,3)
        mask|=colour_mask(size,uv,tri,np.ones(len(uv),bool))
    mask=ndi.maximum_filter(mask,7)
    result=np.where(mask[:,:,None],image,np.uint8(0))
    stream=BytesIO()
    Image.fromarray(result).save(stream,format="PNG")
    key=colour_view(tree)
    binary=bytearray()
    for i,view in enumerate(tree["bufferViews"]):
        a,b=span(tree,i)
        content=stream.getvalue() if i==key else raw[a:b]
        view.update(byteOffset=len(binary),byteLength=len(content))
        binary.extend(content)
        binary.extend(bytes((-len(binary))%4))
    return binary,int(mask.sum())


def write(scene,raw,key,image,file):
    tree,binary,keep=isolate(scene,raw,key)
    binary,count=atlas(tree,binary,image)
    save_glb(tree,binary,file)
    tree,binary=read_glb(file)
    a,b=joint_frames(scene,raw)
    x,y=joint_frames(tree,binary)
    if not np.array_equal(a[:,keep],x) or not np.array_equal(b[:,keep],y):raise ValueError("Moved joints")
    return dict(joints=len(keep),texels=count,frames=len(x),meshes=[m["name"] for m in tree["meshes"]])


def combine(paths,destination,occupied=None,horse_contact=None):
    """No transforms, retiming or replacement surfaces. One animation drives three skins."""
    clip=dict(name="Walk",samplers=[],channels=[])
    keys_in=ACTORS if "archer" in paths else ("horse","chariot","driver")
    if set(paths)!=set(keys_in):raise ValueError("Check assembly roles")
    roots=dict(name="Chariot archer" if "archer" in paths else "Chariot",nodes=[])
    out=dict(asset=dict(version="2.0",generator="RoR independent actors"),scene=0,
             scenes=[roots],animations=[clip])
    keys=("nodes","skins","meshes","materials","textures","samplers","images","accessors","bufferViews")
    out.update({k:[] for k in keys})
    binary=bytearray()
    clock=None
    for key in keys_in:
        tree,raw=read_glb(paths[key])
        skin,=tree["skins"]
        root,=tree["scenes"]
        animation,=tree["animations"]
        if skin["name"]!=key or any(owner(m["name"],keys_in[2])!=key for m in tree["meshes"]):
            raise ValueError("Wrong actor "+key)
        for sampler in animation["samplers"]:
            ticks=accessor(tree,raw,sampler["input"])
            if clock is None:clock=ticks.copy()
            if not np.array_equal(clock,ticks):raise ValueError("Different clip times")
        if key=="chariot" and occupied is not None:
            raw,_=atlas(tree,raw,occupied)
        if key=="horse" and horse_contact is not None:
            raw,_=atlas(tree,raw,horse_contact)
        base={k:len(out[k]) for k in keys}
        for v in tree["bufferViews"]:v["byteOffset"]=v.get("byteOffset",0)+len(binary)
        for a in tree["accessors"]+tree["images"]:a["bufferView"]+=base["bufferViews"]
        for t in tree["textures"]:
            t["source"]+=base["images"]
            if "sampler" in t:t["sampler"]+=base["samplers"]
        for m in tree["materials"]:
            m["name"]=key+"."+m["name"]
            for title,spec in m["pbrMetallicRoughness"].items():
                if title.endswith("Texture"):spec["index"]+=base["textures"]
        for m in tree["meshes"]:
            for p in m["primitives"]:
                p["material"]+=base["materials"]
                p["indices"]+=base["accessors"]
                for fields in [p["attributes"],*p["targets"]]:
                    for k in fields:fields[k]+=base["accessors"]
        skin["inverseBindMatrices"]+=base["accessors"]
        skin["skeleton"]+=base["nodes"]
        skin["joints"]=[i+base["nodes"] for i in skin["joints"]]
        for n in tree["nodes"]:
            if "children" in n:n["children"]=[i+base["nodes"] for i in n["children"]]
            if "mesh" in n:
                n["mesh"]+=base["meshes"]
                n["skin"]+=base["skins"]
        roots["nodes"].extend(i+base["nodes"] for i in root["nodes"])
        for ch in animation["channels"]:
            ch["sampler"]+=len(clip["samplers"])
            ch["target"]["node"]+=base["nodes"]
        for sampler in animation["samplers"]:
            for k in ("input","output"):sampler[k]+=base["accessors"]
        for k in ("samplers","channels"):clip[k].extend(animation[k])
        for k in keys:out[k].extend(tree.get(k,[]) if k=='samplers' else tree[k])
        binary.extend(raw)
        binary.extend(bytes((-len(binary))%4))
    if not out["samplers"]:del out["samplers"]
    save_glb(out,binary,destination)
    return dict(skins=len(out["skins"]),meshes=len(out["meshes"]),frames=len(clock)-1)