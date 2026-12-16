"""Export a complementary animated driver and a cart with the foot shadows removed."""
from copy import deepcopy
from io import BytesIO
import json
import subprocess

import numpy as np
from PIL import Image

from audit_export import validate
from night_worker import BLENDER,HERE,VALIDATOR,save,sha,throttle
from refine_cart_publish import pixels,colour_view,span
from refine_cart_palette_review import painted
from refine_grain import inverse
from refine_woodwork import CARTS
from refine_source import ASSETS,discover,output_folder
from rig_gltf import TO_GLTF,accessor,read_glb,save_glb


def stain_free(colour,xy,feet,name):
    """Continue the same planks underneath the feet using nearby exposed grain."""
    from scipy.spatial import cKDTree
    from scipy import ndimage as ndi
    x,y=xy.T
    nearest=cKDTree(feet).query(xy)[0]
    dist=np.clip((nearest-3.)/12.,0.,1.)
    reliability=dist**2*(3.-2.*dist)
    spacing={"chariot":18.9,"scythed_chariot":24.9,"chariot_archer":9.1}[name]
    offset={"chariot":.1,"scythed_chariot":.45,"chariot_archer":-2.7}[name]
    xi=(x-offset)%spacing-.5*spacing
    if name=="chariot_archer":
        profile=1.-.068*np.exp(-.5*(xi/.55)**2)
    else:
        profile=1.-.54*np.exp(-.5*(xi/.70)**2)+.113*np.exp(-.5*((xi-1.42)/.73)**2)
    flat=colour.astype(float)/(.35+.65*profile[:,None])
    intensity=flat.mean(1)
    reliable=(reliability>.93)&(np.abs(xi)>1.65)
    if reliable.sum()<50:raise ValueError("Check exposed platform")
    low,mid,high=np.quantile(intensity[reliable],[.25,.62,.9])
    valid=reliability*np.clip((intensity-.35*mid)/(.55*mid),0.,1.)*(np.abs(xi)>1.3)
    sample=xy[:,::-1]+[0.,64.]
    def smooth(w,scale):
        sheet=np.zeros((126,130,4))
        np.add.at(sheet,tuple(np.rint(sample).astype(int).T),np.column_stack([flat*w[:,None],w]))
        a=ndi.gaussian_filter(sheet,(*scale,0.))
        rgb=np.stack([ndi.map_coordinates(v,sample.T,order=1) for v in np.moveaxis(a,-1,0)],axis=-1)
        return rgb[:,:3]/np.maximum(.00001,rgb[:,3:]),rgb[:,3]
    local,n=smooth(valid,(9.,4.))
    broad,_=smooth(valid,(23.,17.))
    w=np.clip(n[:,None]/.94,0.,1.)
    shade=w*local+(1.-w)*broad
    shade=np.maximum(shade,np.quantile(flat[reliable],.31,axis=0)*.89)
    # Copy a high-frequency residual from the closest illuminated parallel strip.
    narrow,_=smooth(np.ones(len(x)),(2.2,1.3))
    residual=np.clip((flat-narrow).mean(1),-13.,15.)
    donors=np.flatnonzero(reliable&(intensity>low*.72)&(intensity<high*1.35))
    if not len(donors):raise ValueError("No matching grain")
    samples=[]
    tree=cKDTree(xy[donors])
    for shift in [[spacing,0.],[-spacing,0.],[0.,spacing],[0.,-spacing]]:
        error,which=tree.query(xy+shift)
        samples.append((residual[donors[which]],1./(1.+error)))
    grain=sum(a*w for a,w in samples)/sum(w for _,w in samples)
    # Preserve natural variation in the exposed wood, without the hard shoe edge.
    light=np.clip((flat-shade).mean(1),-30.,25.)
    tone=light*.44*reliability+.66*(1.-reliability)*grain
    result=(shade+tone[:,None]*[1.23,.97,.63])*profile[:,None]
    return np.rint(np.clip(result,0.,255.)).astype(np.uint8)


def platform(src,scene,data,atlas,info):
    """Only alter texels owned by the top of the floor, excluding all other UV islands."""
    from refine_cart_palette import setup,chart
    kind,f,u,tex=setup(src)
    if atlas.shape!=tex.shape:raise ValueError("Check assembly size")
    start=info["start"]
    labels=chart(kind,f,u,len(tex),start)
    r,c=np.where(labels==1)
    mesh,=[m for m in scene["meshes"] if m["name"]=="Wooden floor"]
    part,=mesh["primitives"]
    a=part["attributes"]
    with np.load(src/"standing.npz") as parts,np.load(src/"correction.npz") as pack:
        foot=pack["base"][parts["sole"],:2]
        scale=float(pack["scale"])
    v=(accessor(scene,data,a["POSITION"])@TO_GLTF)/scale
    uv=accessor(scene,data,a["TEXCOORD_0"])*(len(tex)-1)-start
    faces=accessor(scene,data,part["indices"]).reshape(-1,3)
    xy=inverse(uv,faces,v,CARTS[src.name],np.column_stack([c,r]))
    valid=np.isfinite(xy[:,0])
    if valid.sum()!=info["grain"]["top_texels"] or len(foot)!=40:
        raise ValueError("Check deck geometry")
    index=r[valid]+start,c[valid]+start
    fresh=atlas.copy()
    fresh[index]=stain_free(atlas[index],xy[valid],foot,src.name)
    changed=(fresh!=atlas).any(2)
    if changed.sum()<1000 or changed.sum()!=changed[index].sum():
        raise ValueError("Check clean platform coverage")
    return fresh,int(changed.sum())


def reindex(items,keep):
    idx={i:j for j,i in enumerate(sorted(set(keep)))}
    if not idx or min(idx)<0 or max(idx)>=len(items):raise ValueError("Bad subset index")
    return [items[i] for i in idx],idx


def subset(scene,raw,actor,atlas=None):
    """Keep the original skeleton and every key. Remove unneeded mesh data, including morphs."""
    t=deepcopy(scene)
    root,=t["scenes"]
    clip,=t["animations"]
    skin,=t["skins"]
    names=[m["name"] for m in t["meshes"]]
    if names.count("Driver")!=1 or len(names)!=len(set(names)):
        raise ValueError("Check driver node")
    t["meshes"],mid=reindex(t["meshes"],[i for i,n in enumerate(names) if (n=="Driver")==actor])
    nodes=t["nodes"]
    keep=[i for i,n in enumerate(nodes) if "mesh" not in n or n["mesh"] in mid]
    removed=set(range(len(nodes)))-set(keep)
    if (not removed<=set(root["nodes"]) or any("children" in nodes[i] for i in removed)
            or any("mesh" not in nodes[i] or nodes[i].get("skin")!=0 for i in removed)):
        raise ValueError("Expected top-level skinned nodes")
    t["nodes"],nid=reindex(nodes,keep)
    for n in t["nodes"]:
        if "children" in n:n["children"]=[nid[j] for j in n["children"]]
        if "mesh" in n:n["mesh"]=mid[n["mesh"]]
    root["nodes"]=[nid[i] for i in root["nodes"] if i in nid]
    skin["joints"]=[nid[i] for i in skin["joints"]]
    if "skeleton" in skin:skin["skeleton"]=nid[skin["skeleton"]]
    channels=[]
    for ch in clip["channels"]:
        target=ch["target"]
        if target["node"] in removed:
            if target["path"]!="weights":raise ValueError("Lost bone track")
            continue
        target["node"]=nid[target["node"]]
        channels.append(ch)
    clip["channels"]=channels
    if (len({ch["sampler"] for ch in channels})!=len(clip["samplers"]) or
            sum(ch["target"]["path"]=="weights" for ch in channels)!=len(mid)):
        raise ValueError("Missing or orphaned animation")
    # Record every accessor reference before compacting either table.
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
    colour=colour_view(scene)
    binary=bytearray()
    for before,after in vid.items():
        a,b=span(scene,before)
        content=raw[a:b]
        if atlas is not None and before==colour:
            stream=BytesIO()
            Image.fromarray(atlas).save(stream,format="PNG")
            content=stream.getvalue()
        t["bufferViews"][after].update(byteOffset=len(binary),byteLength=len(content))
        binary.extend(content)
        binary.extend(bytes((-len(binary))%4))
    return t,binary,aid,vid


def publish(folder,stem,scene,binary,atlas):
    driver=stem=="driver"
    t,raw,aid,vid=subset(scene,binary,driver,None if driver else atlas)
    file=folder/(stem+".glb")
    if file.exists():raise FileExistsError(file)
    save_glb(t,raw,file)
    issues=validate(file,VALIDATOR,folder/(stem+".validation.json"))
    if issues["numWarnings"] or issues["numErrors"]:raise ValueError("Invalid split GLB")
    final,buf=read_glb(file)
    if final!=t or not np.array_equal(pixels(final,buf),atlas):raise ValueError("Changed material")
    for old,new in aid.items():
        if not np.array_equal(accessor(scene,binary,old),accessor(final,buf,new)):
            raise ValueError("Changed geometry or animation")
    for old,new in vid.items():
        if old!=colour_view(scene):
            a,b=span(scene,old)
            x,y=span(final,new)
            if binary[a:b]!=buf[x:y]:raise ValueError("Unexpected binary change")
    return dict(meshes=[m["name"] for m in t["meshes"]],accessors=len(aid),joints=len(t["skins"][0]["joints"]),
                channels=len(t["animations"][0]["channels"]),sha256=sha(file))


def export(edition,name,lining=False):
    folder=output_folder(edition,name)
    src,_,info,atlas=painted(folder,name)
    if "grain" not in info:raise ValueError("Check floor atlas")
    scene,data=read_glb(folder/"assembly.glb")
    fresh,changed=platform(src,scene,data,atlas,info)
    extra={}
    if lining:
        from refine_lining import repaint
        fresh,details=repaint(src,scene,data,fresh,info)
        extra["lining"]=details
    records={key:publish(folder,key,scene,data,atlas if key=="driver" else fresh) for key in ("driver","cart")}
    if (records["driver"]["meshes"]!=["Driver"] or "Driver" in records["cart"]["meshes"]
            or set(records["cart"]["meshes"]+["Driver"])!=set(info["parts"])):
        raise ValueError("Incorrect partition")
    save(folder/"split.json",dict(source=info["files"]["assembly.glb"],geometry=info["geometry"],
                                  objects=records,changed=changed,**extra))
    print("Partition",name,records,changed,flush=True)


def check(edition,name):
    folder=output_folder(edition,name)
    src,_,info,_=painted(folder,name)
    unit=discover(ASSETS)[name]
    record=json.loads((folder/"split.json").read_bytes())
    if (record["source"]!=sha(folder/"assembly.glb") or record["geometry"]!=info["geometry"]
            or any(sha(folder/f"{key}.glb")!=r["sha256"] for key,r in record["objects"].items())):
        raise ValueError("Check detached parts")
    subprocess.run([str(BLENDER),"--background","--factory-startup","--threads","1",
                    "--python-exit-code","1","--python",str(HERE/"refine_detach_blender.py"),"--",
                    str(src),str(folder),str(unit.ms)],check=True)


if __name__=="__main__":
    import argparse
    from refine_cart_gallery import UNITS
    parser=argparse.ArgumentParser()
    parser.add_argument("edition")
    parser.add_argument("names",nargs="+",choices=tuple(UNITS))
    parser.add_argument("--stage",choices=["export","check","both"],default="both")
    parser.add_argument("--lining",action="store_true",help="Reconstruct hidden interior bands in the empty cart")
    args=parser.parse_args()
    throttle(1)
    for name in args.names:
        if args.stage!="check":export(args.edition,name,args.lining)
        if args.stage!="export":check(args.edition,name)