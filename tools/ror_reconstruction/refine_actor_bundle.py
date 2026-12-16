"""Build the three autonomous models, then import those files alone for assembly."""
import argparse
import numpy as np

from night_worker import save,sha,throttle
from refine_action_bundle import checked
from refine_actor_cloth import recover
from refine_actor_glb import write,combine
from refine_actor_roles import actors
from refine_cart_publish import pixels
from refine_silhouette_export import validate_export,run_blender,colour_mask
from refine_silhouette_fit import read
from refine_source import ASSETS,discover,output_folder
from rig_gltf import read_glb,read_mesh


def seating(tag,f,uv,empty,tex):
    # Reuse the occupied shading of the wooden floor. On the inner wall
    # retain only compatible blue paint, never skin or clothing highlights.
    out=empty.copy()
    floor=colour_mask(len(tex),uv,f,tag=="Deck")
    wall=colour_mask(len(tex),uv,f,tag=="Body")
    r,g,b=tex.astype(np.int16).transpose(2,0,1)
    keep=wall&(b>1.55*r+2)&(b>1.35*g+2)&(r<32)&(g<38)&(b<108)
    out[keep]=np.rint(.78*tex[keep]+.22*empty[keep])
    out[floor]=tex[floor]
    return out


def build(src,dest,unit,contact=False):
    old=checked(src,"result.json")
    t,b=read_glb(src/"assembly.glb")
    ids=np.load(src/"groups.npz")["weld"]
    with np.load(src/"correction.npz") as p:xyz=p["base"][ids]
    tag=np.load(src/"standing.npz")["roles"][ids]
    _,_,f,uv,tex=read_mesh(src/"walk.glb")
    if not np.array_equal(tex,pixels(t,b)):raise ValueError("Check atlas")
    if len(set(m["name"] for m in t["meshes"]))!=len(t["meshes"]):raise ValueError("Duplicate part")
    required={"Driver","Horse","Shafts"} if src.name!="scythed_chariot" else {"Horse.L","Horse.R","Driver","Drawbar"}
    if not required<={m["name"] for m in t["meshes"]}:raise ValueError("Incomplete chariot")
    empty=pixels(*read_glb(src/"cart.glb"))
    # Each autonomous file is always clean. Only the occupied assembly
    # can receive a separate contact pass on the floor and lining.
    cloth=None
    animal=tex
    if src.name=="chariot_archer":
        animal,cloth=recover(xyz,np.ascontiguousarray(f[tag[f[:,0]]=="Horse"],np.int32),uv,tex)
    images={"chariot":empty,actors(src.name)[2]:tex,"horse":animal}
    dest.mkdir(exist_ok=False,parents=True)
    paths={key:dest/(key+".glb") for key in actors(src.name)}
    objects={}
    for key,path in paths.items():
        objects[key]=write(t,b,key,images[key],path)
        validate_export(dest,key)
        objects[key]["file"]=sha(path)
    plate=seating(tag,f,uv,empty,tex) if contact else None
    if contact and src.name!="chariot_archer":plate=tex
    scene=combine(paths,dest/"assembly.glb",plate)
    if scene["skins"]!=3 or scene["frames"]!=45 or scene["meshes"]!=len(t["meshes"]):
        raise ValueError("Wrong number of actors")
    validate_export(dest,"assembly")
    save(dest/"split.json",dict(objects=objects,scene=scene,cloth=cloth))
    run_blender("refine_actor_blender.py",src,dest,unit.ms)
    check=read(dest/"split.motion.json")
    print(check,flush=True)
    save(dest/"actors.json",dict(source=sha(src/"result.json"),rig=src.parent.name,parent=old["parent"],
         objects=objects,scene=scene,cloth=cloth,contact=contact,checks=check,
         files={p.name:sha(p) for p in dest.iterdir()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("src")
    parser.add_argument("dest")
    parser.add_argument("--contact",action="store_true")
    parser.add_argument("--unit",default="chariot_archer")
    args=parser.parse_args()
    throttle(2)
    unit=discover(ASSETS)[args.unit]
    build(output_folder(args.src,unit.name),output_folder(args.dest,unit.name),unit,args.contact)