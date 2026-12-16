"""One horse mesh, clean coat when detached, baked shading next to the shafts."""
import argparse
from copy import deepcopy
from shutil import copyfile

import numpy as np

from night_worker import save,sha,throttle
from refine_action_bundle import checked
from refine_actor_glb import combine
from refine_actor_stage import Stage
from refine_flank_shape import sides
from refine_passenger_export import transfer
from refine_rim_fit import read
from refine_silhouette_export import run_blender,validate_export
from refine_silhouette_fit import read as metadata
from refine_source import output_folder


def textures(photos,rig,actors):
    maps=checked(photos,"maps.json")
    if maps["source"]!=sha(actors/"actors.json") or maps["rig"]!=sha(rig/"result.json"):
        raise ValueError("Check texture registration")
    with np.load(photos/"maps.npz") as data:
        solo=data["clean"]
        contact=data["contact"]
    if solo.shape!=contact.shape or np.array_equal(solo,contact):raise ValueError("Missing shading")
    return solo,contact,dict(maps=sha(photos/"maps.json"),name=photos.parent.name,
                             before=maps["before"],solo=maps["solo"],after=maps["options"][0])


def build(rig,actors,photos,dest):
    rec=checked(rig,"result.json")
    old=checked(actors,"actors.json")
    src=output_folder(rec["parent"],rig.name)
    if rec["source"]!=sha(src/"result.json") or rec["source"]!=old["source"]:
        raise ValueError("Check original assembly")
    stage=Stage(src,actors)
    pack,f,tag,sk=read(rig)
    ids,tri,_,_=stage.actors["horse"]
    image,shade,audit=textures(photos,rig,actors)
    dest.mkdir(exist_ok=False,parents=True)
    paths={key:dest/(key+".glb") for key in stage.names}
    objects=deepcopy(old["objects"])
    for key,path in paths.items():
        if key=="horse":
            transfer(actors/path.name,path,pack,ids,tri,image,horse=True)
        else:
            copyfile(actors/path.name,path)
            if sha(path)!=objects[key]["file"]:raise ValueError("Changed "+key)
        validate_export(dest,key)
        objects[key]["file"]=sha(path)
    scene=combine(paths,dest/"assembly.glb",stage.plate,shade)
    if scene!=old["scene"]:raise ValueError("Assembly changed")
    validate_export(dest,"assembly")
    save(dest/"split.json",dict(objects=objects,scene=scene))
    run_blender("refine_actor_blender.py",rig,dest,stage.seq.unit.ms)
    check=metadata(dest/"split.motion.json")
    with np.load(src/"correction.npz") as p:fixed=sides(p["points"],tag)==0.
    if rig.name=="chariot_archer":fixed[-8885:]=True
    delta=np.linalg.norm(np.load(dest/"blender.npy")-stage.positions,axis=2)
    if delta[:,fixed].max()>.001:raise ValueError("Motion outside the flanks")
    print(dest.name,check,"protected",float(delta[:,fixed].max()),flush=True)
    save(dest/"actors.json",dict(source=sha(rig/"result.json"),rig=rig.parent.name,parent=rec["parent"],
         previous=actors.parent.name,original=sha(actors/"actors.json"),colour=audit,objects=objects,
         scene=scene,person=False,horse=True,flank=True,contact=True,checks=check,
         protected=float(delta[:,fixed].max()),files={p.name:sha(p) for p in dest.iterdir()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("rig","actors","photos","dest"):parser.add_argument(arg)
    parser.add_argument("unit",choices=["chariot","chariot_archer"])
    args=parser.parse_args()
    throttle(2)
    build(*(output_folder(path,args.unit) for path in (args.rig,args.actors,args.photos,args.dest)))