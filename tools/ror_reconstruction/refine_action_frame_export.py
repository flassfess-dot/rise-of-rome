"""An isolated rigid-body experiment. Leave the selected, complete unit GLBs unchanged."""
import argparse
import json
import shutil

import numpy as np
from scipy.spatial import cKDTree
import trimesh

from audit_export import validate
from night_hull import native
from night_worker import save,sha,throttle,VALIDATOR
from refine_action_export import load_body,verify_import
from refine_action_silhouette import compare,summarize
from refine_asset_diagnose import entries
from refine_source import ROOT,output_folder
from rig_gltf import TO_GLTF,accessor,read_glb,save_glb,read_mesh


def read(f):
    return json.loads(f.read_bytes())


def adjust(source,dest,walk,displacement,scale,chosen):
    tree,buf=read_glb(source)
    raw=bytearray(buf)
    part,=[m["primitives"][0] for m in tree["meshes"] if m["name"]=="Wooden frame"]
    lookup=part["attributes"]
    pos=accessor(tree,raw,lookup["POSITION"])
    normal=accessor(tree,raw,lookup["NORMAL"])
    tri=accessor(tree,raw,part["indices"]).reshape(-1,3)
    v=read_mesh(walk)[0]
    gap,indices=cKDTree(v).query(pos@TO_GLTF)
    if gap.max()>.00001:raise ValueError("Check frame UV split")
    delta=displacement[indices]
    active=np.any(delta,axis=1)
    if not active.any() or np.max(np.linalg.norm(delta,axis=1))>2.501:raise ValueError("Unexpected change")
    u,w=chosen
    if not (0<=u<=2.5 and 0<=w<=2.5):raise ValueError("Check proposed option")
    # Only the bottom rear corners of the two rectangular members are bevelled.
    if (len(np.unique(pos[active],axis=0))!=4 or not np.allclose(delta[active],[0.,-u,w])
            or not np.allclose((pos[active]@TO_GLTF)[:,1:]/scale,[91.4,45.7125],atol=.0002)):
        raise ValueError("Check body version and landmarks")
    old=trimesh.Trimesh(pos.copy(),tri,process=False)
    pos[active]+=(delta[active]@TO_GLTF.T)*scale
    new=trimesh.Trimesh(pos.copy(),tri,process=False)
    touched=active[tri].any(1)
    if (np.min(new.area_faces[touched]/old.area_faces[touched])<.60 or
            np.min((old.face_normals[touched]*new.face_normals[touched]).sum(1))<.70):
        raise ValueError("Excessive change")
    # Source faces meet at hard normal seams. Change only affected flat polygons.
    for j in np.flatnonzero(touched):
        if not np.allclose(new.vertex_normals[tri[j]],new.face_normals[j],atol=.0001):
            raise ValueError("Non-planar panel")
        normal[tri[j]]=new.face_normals[j]
    for key in ("POSITION","NORMAL"):
        info=tree["accessors"][lookup[key]]
        stream=accessor(tree,raw,lookup[key])
        if "min" in info:info.update(min=stream.min(0).tolist(),max=stream.max(0).tolist())
    for mesh in (old,new):
        mesh.merge_vertices(merge_norm=True)
        if not mesh.is_volume:raise ValueError("Check closure")
    save_glb(tree,raw,dest)
    return int(active.sum())


def trial(batch,source,proposal,output):
    name="chariot"
    row=next(row for row in entries(batch)[1] if row[0]==name)
    current=output_folder(row[1],name)
    folder=output_folder(source,name)
    case=output_folder(proposal,name)
    dest=output_folder(output,name)
    meta=read(folder/"body.json")
    proof=read(case/"trial.json")
    if (proof["model"]!=sha(current/"assembly.glb") or row[-1]!=proof["model"]
            or proof["total"]["worse"] or not proof["total"]["better"] or
            any(sha(current/f)!=h for f,h in read(current/"result.json")["files"].items())
            or any(sha(folder/f)!=h for f,h in meta["files"].items())):raise ValueError("Changed source or trial")
    with np.load(case/"candidate.npz") as pack:changes=pack["change"]
    dest.mkdir(parents=True,exist_ok=False)
    count=adjust(folder/"body.glb",dest/"body.glb",current/"walk.glb",changes,meta["scale"],proof["choices"][-1]["offset"])
    check=validate(dest/"body.glb",VALIDATOR,dest/"body.validation.json")
    if check["numErrors"] or check["numWarnings"]:raise ValueError("Check glTF")
    a,b=load_body(folder),load_body(dest)
    for i in [1,2,3]:
        if not np.array_equal(a[i],b[i]):raise ValueError("Topology, UV or colour changed")
    for key in a[-1]:
        if not all(np.array_equal(s,t) for s,t in zip(a[-1][key],b[-1][key],strict=True)):
            raise ValueError("Changed action")
    for f in meta["files"]:
        if f not in ("body.glb","body.validation.json"):shutil.copyfile(folder/f,dest/f)
    meta["reference"]=sha(folder/"body.glb")
    meta["parent_rest_error"]=meta.pop("rest")
    meta["frame_displacement_px"]=float(np.linalg.norm(a[0]-b[0],axis=1).max()/meta["scale"])
    meta["files"]={f:sha(dest/f) for f in meta["files"]}
    save(dest/"body.json",meta)
    verify_import(output,[name])
    lib=native(ROOT)
    before,after=compare(folder,lib),compare(dest,lib)
    result={k:np.concatenate((before[k][:,:,2:],after[k][:,:,2:]),axis=2) for k in before}
    total=np.concatenate(list(result.values()),axis=1)
    rec=dict(trial=sha(case/"trial.json"),changed=count,all=summarize(total),held=summarize(total[2::4]),
             clips={k:dict(all=summarize(v),held=summarize(v[2::4])) for k,v in result.items()})
    np.savez(dest/"footprints.npz",**result)
    save(dest/"diagnostic.json",rec)
    print(rec,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("batch")
    parser.add_argument("source")
    parser.add_argument("proposal")
    parser.add_argument("output")
    args=parser.parse_args()
    throttle(2)
    trial(args.batch,args.source,args.proposal,args.output)