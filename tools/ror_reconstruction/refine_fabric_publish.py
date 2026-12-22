"""Publish the selected atlases without changing geometry, clips or other material channels."""
import argparse
from copy import deepcopy
from io import BytesIO
from hashlib import sha256
import shutil
import traceback

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from night_worker import save,sha,throttle
from refine_action_bundle import checked
from refine_actor_roles import actors
from refine_cart_publish import span
from refine_fabric import CART,entries,inventory
from refine_silhouette_export import validate_export
from refine_source import output_folder
from refine_texture_detail import acceptable
from rig_gltf import read_glb,save_glb


def slots(tree,multi):
    slots={}
    if multi:
        materials=tree["materials"]
    else:
        indices={part["material"] for mesh in tree["meshes"] for part in mesh["primitives"]}
        materials=[tree["materials"][i] for i in sorted(indices)]
    for m in materials:
        slot=m["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        key=m["name"].split(".")[0] if multi else "base"
        image=tree["images"][tree["textures"][slot]["source"]]
        index=image["bufferView"]
        if (image["mimeType"]!="image/png" or
                sum(im.get("bufferView")==index for im in tree["images"])!=1 or
                any(a.get("bufferView")==index for a in tree["accessors"]) or slots.get(key,index)!=index):
            raise ValueError("Check embedded colour textures")
        slots[key]=index
    if len(set(slots.values()))!=len(slots) or not slots:raise ValueError("Ambiguous colour maps")
    return slots


def signature(tree,data,indices):
    copy=deepcopy(tree)
    copy["buffers"][0].pop("byteLength")
    proof={}
    for i,view in enumerate(copy["bufferViews"]):
        view.pop("byteOffset",None)
        if i in indices:view.pop("byteLength")
        else:
            a,b=span(tree,i)
            proof[i]=sha256(memoryview(data)[a:b]).hexdigest()
    return copy,proof


def images(tree,data,keys):
    result={}
    for name,i in keys.items():
        a,b=span(tree,i)
        with Image.open(BytesIO(data[a:b])) as im:
            if im.mode!="RGB":raise ValueError("Unexpected atlas alpha")
            result[name]=np.asarray(im)
    return result


def read_maps(glb,multi=False):
    tree,data=read_glb(glb)
    return images(tree,data,slots(tree,multi))


def write_maps(glb,target,updates,multi=False):
    tree,data=read_glb(glb)
    keys=slots(tree,multi)
    baseline=signature(tree,data,keys.values())
    if set(keys)!=set(updates):raise ValueError("Incomplete colour set")
    payload={}
    for name,index in keys.items():
        stream=BytesIO()
        Image.fromarray(updates[name]).save(stream,format="PNG",compress_level=4)
        payload[index]=stream.getvalue()
    out=bytearray()
    for i,view in enumerate(tree["bufferViews"]):
        a,b=span(tree,i)
        part=payload[i] if i in payload else memoryview(data)[a:b]
        view.update(byteOffset=len(out),byteLength=len(part))
        out.extend(part)
        out.extend(bytes((-len(out))%4))
    save_glb(tree,out,target)
    scene,binary=read_glb(target)
    current=slots(scene,multi)
    if signature(scene,binary,current.values())!=baseline:raise ValueError("Changed non-colour data")
    saved=images(scene,binary,current)
    if any(not np.array_equal(saved[k],v) for k,v in updates.items()):
        raise ValueError("Invalid output atlas")
    return len(baseline[1])


def separate(colour,roles):
    size=len(colour)//2
    if colour.shape!=(2*size,2*size,3) or len(roles)!=3:raise ValueError("Expected a composite atlas")
    return {name:colour[i//2*size:(i//2+1)*size,i%2*size:(i%2+1)*size].copy()
            for i,name in enumerate(roles)}


def detached(single,occupied,new):
    # Protected regions include contact shadows and the cabin interior, which
    # differ when a person is not standing in the carriage.
    keep=ndi.maximum_filter(np.any(single!=occupied,axis=2),size=7)
    return np.where(keep[:,:,None],single,new)


def publish(n,row,detail,dest):
    rec=checked(detail,"detail.json")
    src=output_folder(row["version"],n)
    path=src/rec["file"]
    if (rec["source"]!=row["source"] or sha(path)!=row["source"] or
            rec["total"]!=row["count"] or rec["name"]!=n):
        raise ValueError("Source changed")
    cart=n in CART
    roles=actors(n) if cart else ()
    dest.mkdir(exist_ok=True,parents=True)
    leaves=[path.name]+[key+".glb" for key in roles]
    proof={}
    if rec["selection"]=="original":
        for leaf in leaves:
            shutil.copyfile(src/leaf,dest/leaf)
            if sha(src/leaf)!=sha(dest/leaf):raise ValueError("Copy mismatch")
    else:
        if n=="priest" and rec["selection"]=="linen":
            from refine_fabric_linen import improves
            if not improves(rec["before"],rec["after"],rec["previous"],rec["current"]):
                raise ValueError("Check linen texture")
        elif not acceptable(rec["before"],rec["after"]):raise ValueError("Check detail scores")
        new=np.asarray(Image.open(detail/"base.png"))
        if new.shape!=(rec["side"],rec["side"],3):raise ValueError("Invalid atlas")
        maps=separate(new,roles) if cart else {"base":new}
        old=read_maps(path,cart)
        if any(maps[key].shape!=item.shape for key,item in old.items()):raise ValueError("Atlas resized")
        proof[path.name]=write_maps(path,dest/path.name,maps,cart)
        for key in roles:
            item=src/(key+".glb")
            single=read_maps(item)["base"]
            updated=detached(single,old[key],maps[key])
            proof[item.name]=write_maps(item,dest/item.name,{"base":updated})
    for leaf in leaves:validate_export(dest,leaf[:-4])
    result=dict(name=n,source=row["source"],version=row["version"],file=path.name,detail=sha(detail/"detail.json"),
                selection=rec["selection"],buffers=proof,files={leaf:sha(dest/leaf) for leaf in leaves})
    save(dest/"model.json",result)
    print("verified",n,rec["selection"],proof,flush=True)


def batch(detail,dest,rows,only=None):
    errors=[]
    for n in only or sorted(rows):
        src=output_folder(detail,n)
        folder=output_folder(dest,n)
        if not (src/"detail.json").exists():continue
        if (folder/"model.json").exists():
            if checked(folder,"model.json")["detail"]!=sha(src/"detail.json"):raise ValueError("Stale export")
            continue
        try:publish(n,rows[n],src,folder)
        except Exception:
            errors.append(n)
            traceback.print_exc()
    if errors:raise ValueError(errors)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("baskets")
    cli.add_argument("detail")
    cli.add_argument("dest")
    cli.add_argument("models",nargs="*")
    args=cli.parse_args()
    throttle(2)
    rows=inventory() if args.baskets=="prior" else entries(args.baskets)
    batch(args.detail,args.dest,rows,args.models)