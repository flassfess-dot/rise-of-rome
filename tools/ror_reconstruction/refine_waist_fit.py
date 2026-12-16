"""Bind the measured pelvis and solve the legs, then verify the actual exported motion."""
import argparse
import shutil
import numpy as np
import torch
import trimesh

from night_worker import save,sha
from refine_action_bundle import checked
from refine_cart_views import gpu,Kernels,light
from refine_contours import edge_faces
from refine_deform import replay_error
from refine_fit import Skin
from refine_guard_correct import triangle_ratios
from refine_impact import sweep
from refine_pitch_fit import evaluate,confirm
from refine_silhouette_export import validate_export
from refine_source import output_folder
from refine_subframe import affine
from refine_waist_glb import extend
from refine_waist_joints import animate
from refine_waist_sources import UNITS
from refine_waist_track import mesh_data,region


def separate(sk,driver):
    def bones(verts):
        return set(sk.ids[verts[:,None]&(sk.weights>0.)])
    a,b=bones(driver),bones(~driver)
    if a&b or sk.names.index("Detail.Frame") in a:
        raise ValueError("The driver and carriage still share skin weights")
    return dict(driver=len(a),cart=len(b),shared=0)


def build(src,guide,dest,amount):
    def log(*a):print(src.name,*a,flush=True)
    checked(src,"result.json")
    proof=checked(guide,"registration.json")
    if proof["source"]!=sha(src/"result.json"):raise ValueError("Different source")
    motion=np.load(guide/"belt.npz")["motion"]
    old=Skin.load(src/"skin.npz")
    pack,role,faces,weld=mesh_data(src)
    v=pack["base"]
    driver=role=="Driver"
    chosen=region(v,role,src.name)
    sk,info=animate(old,src.name,v,driver,chosen,motion,amount)
    info["influences"]=separate(sk,driver)
    mesh=trimesh.Trimesh(v,faces,process=False)
    if not mesh.is_volume:raise ValueError("Open assembly")
    k=Kernels()
    p=evaluate(affine(sk,1),gpu(v),gpu(pack["weights"]),gpu(pack["shape"]))
    before=gpu(pack["points"])
    edges=edge_faces(faces)[:,:2]
    area,stretch=triangle_ratios(before,p,gpu(faces[chosen[faces].any(1)],torch.long),
                                gpu(edges[chosen[edges].any(1)],torch.long))
    info.update(minimum_area=float(area.min()),short=float(stretch.min()),long=float(stretch.max()))
    if info["minimum_area"]<.4 or info["short"]<.63 or info["long"]>1.45:raise ValueError("Fold "+str(info))
    with np.load(src/"standing.npz") as data:sole=data["sole"]
    info["heel"]=float((p[:,sole]-before[:,sole]).norm(dim=2).max())
    info["fixed"]=float((p[:,~driver]-before[:,~driver]).norm(dim=2).max())
    info["movement"]=float((p[:,driver]-before[:,driver]).norm(dim=2).max())
    if max(info["heel"],info["fixed"])>.001 or info["movement"]<.5:raise ValueError("Moving floor")
    log(info)
    dest.mkdir(exist_ok=False,parents=True)
    scale=float(pack["scale"])
    for key in ("standing.npz","standing.json","groups.npz","axle.json","pitch.npz"):
        if (src/key).exists():shutil.copyfile(src/key,dest/key)
    np.savez(dest/"surface.npz",v=v,f=faces)
    np.savez(dest/"correction.npz",**dict(pack,points=p.cpu().numpy()))
    sk.save(dest/"skin.npz")
    file=dest/"walk.glb"
    info["bones"]=extend(src/"walk.glb",file,sk,scale,weld,driver)
    validate_export(dest,"walk")
    info["replay"]=replay_error(file,mesh,scale,p.cpu().numpy())
    if info["replay"]>.001:raise ValueError("Different animation "+str(info))
    log("GLB",len(sk.names),info["replay"])
    hits=sweep(k,mesh,sk,pack["shape"],128)
    actual,times,proof=confirm(mesh,sk,pack["shape"],hits,sk.names.index("Detail.Frame"))
    if len(actual):raise ValueError("Unresolved contact "+str(actual[:5]))
    log("checked",len(hits),len(actual),proof)
    save(dest/"fit.json",dict(parent=src.parent.name,source=sha(src/"result.json"),motion=sha(guide/"registration.json"),
         changes=info,samples=45*128,verify=times,separation=proof,
         files={p.name:sha(p) for p in dest.iterdir() if p.is_file()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("parent","motion","output"):parser.add_argument(arg)
    parser.add_argument("unit",choices=UNITS)
    parser.add_argument("--amount",type=float,default=1.)
    args=parser.parse_args()
    light()
    build(*(output_folder(x,args.unit) for x in (args.parent,args.motion,args.output)),args.amount)