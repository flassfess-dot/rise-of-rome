"""Publish complementary driver/cart exports and compare the emitted poses to their input clips."""
import argparse
import shutil
import numpy as np

from night_hull import native
from night_review import playback
from night_worker import save,sha,throttle
from refine_action_bundle import checked
from refine_cart_publish import pixels,signature
from refine_phase_motion import replay,summary
from refine_silhouette_fit import read
from refine_silhouette_publish import evaluate
from refine_source import ASSETS,ROOT,PixelCentre,output_folder,discover
from refine_tail_export import assembly
from refine_waist_sources import UNITS
from rig_gltf import read_glb,read_mesh


def order(src,dest,shade):
    scene,raw=read_glb(dest/"walk.glb")
    tex=pixels(scene,raw)
    prior=pixels(*read_glb(src/"walk.glb"))
    clean=pixels(*read_glb(src/"cart.glb"))
    changed=np.any(prior!=tex,axis=2)
    if changed.sum()!=shade["changed"] or np.any(prior[changed]!=clean[changed]):
        raise ValueError("Modified cart or foot shadows")
    clean[changed]=tex[changed]
    names=read(src/"parts.json")["parts"]
    with np.load(dest/"groups.npz") as packed:groups,weld=packed["group"],packed["weld"]
    with np.load(dest/"standing.npz") as standing:roles=standing["roles"]
    if not np.array_equal(roles=="Driver",groups==[p["name"] for p in names].index("Driver")):
        raise ValueError("Driver ownership")
    return tex,clean,groups,weld,read_mesh(dest/"walk.glb")[2]


def build(fit,paint,dest,unit):
    geometry=checked(fit,"fit.json")
    shade=checked(paint,"paint.json")
    src=output_folder(geometry["parent"],unit.name)
    prior=checked(src,"result.json")
    if geometry["source"]!=sha(src/"result.json") or shade["fit"]!=sha(fit/"fit.json"):
        raise ValueError("Check driver inputs")
    dest.mkdir(exist_ok=False,parents=True)
    for name in geometry["files"]:
        if name not in ("walk.glb","walk.validation.json"):shutil.copyfile(fit/name,dest/name)
    for name in ("walk.glb","walk.validation.json"):shutil.copyfile(paint/name,dest/name)
    if signature(*read_glb(fit/"walk.glb"))!=signature(*read_glb(dest/"walk.glb")):
        raise ValueError("Geometry changed after tinting")
    assembly(src,dest,unit,*order(src,dest,shade))
    print(unit.name,"assembled",read(dest/"assembly.json")["minimum"],flush=True)
    seq=PixelCentre(unit)
    old=playback(src/"walk.glb")
    new=playback(dest/"walk.glb")
    if not np.array_equal(new[0],playback(fit/"walk.glb")[0]):raise ValueError("Animation mismatch")
    initial=np.asarray(read(src/"scores.json")["values"])[:,:,1]
    result=np.empty_like(initial)
    data=replay(native(ROOT),seq,old,new,initial,result)
    values=np.stack([initial,result],2)
    stats=evaluate(values)
    save(dest/"scores.json",dict(values=values.tolist()))
    np.save(dest/"transitions.npy",data)
    record=dict(name=src.name,source=prior["files"]["assembly.glb"],parent=src.parent.name,
                rig=dest.parent.name,fit=sha(fit/"fit.json"),paint=sha(paint/"paint.json"),
                summary=stats,temporal=dict(all=summary(data),seam=summary(data[:,[-1]])),
                driver=geometry["changes"],fabric=shade["stats"])
    save(dest/"bundle.json",dict(record,files={p.name:sha(p) for p in dest.iterdir() if p.is_file()}))
    print(unit.name,stats,record["temporal"]["all"],flush=True)


def seal(fit,verify,dest):
    record=checked(dest,"bundle.json")
    check=checked(verify,"verified.json")
    if (check["fit"]!=record["fit"] or check["fit"]!=sha(fit/"fit.json")
            or any(sha(verify/f)!=sha(fit/f) for f in ("walk.glb","skin.npz","correction.npz","axle.json"))
            or signature(*read_glb(verify/"walk.glb"))!=signature(*read_glb(dest/"walk.glb"))):
        raise ValueError("Unverified geometry")
    if (dest/"result.json").exists():raise FileExistsError(dest)
    for f in ("geometry.json","additional.json"):shutil.copyfile(verify/f,dest/f)
    save(dest/"result.json",dict(record,check=sha(verify/"verified.json"),
                                files={p.name:sha(p) for p in dest.iterdir() if p.is_file()}))
    print(dest.name,sha(dest/"assembly.glb"))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("build","seal"))
    for arg in ("fit","input","output"):parser.add_argument(arg)
    parser.add_argument("names",nargs="+",choices=UNITS)
    args=parser.parse_args()
    throttle(2)
    units=discover(ASSETS)
    for name in args.names:
        folders=[output_folder(path,name) for path in (args.fit,args.input,args.output)]
        if args.mode=="build":build(*folders,units[name])
        else:seal(*folders)