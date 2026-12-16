"""Expand a cyclic corrective basis while keeping one indexed skin and its original joint channels."""
import tempfile
from pathlib import Path

import numpy as np

from night_worker import sha
from refine_cart_publish import span
from refine_correct import phase_schedule
from refine_correct_glb import write_shapes
from refine_silhouette_basis import verify_extension
from refine_silhouette_fit import read
from refine_source import output_folder
from rig_gltf import read_glb,save_glb,accessor


def strip(tree,binary):
    """Remove only a contiguous final block written by write_shapes."""
    mesh,=tree["meshes"]
    part,=mesh["primitives"]
    clip,=tree["animations"]
    entry=clip["channels"].pop()
    if entry["target"]["path"]!="weights" or entry["sampler"]!=len(clip["samplers"])-1:
        raise ValueError("Unexpected corrective channel")
    track=clip["samplers"].pop()
    if (track["input"]!=clip["samplers"][0]["input"] or track["interpolation"]!="LINEAR"
            or tree["nodes"][entry["target"]["node"]].get("mesh")!=0):
        raise ValueError("Unexpected timeline")
    keys=part.pop("targets")
    if (not keys or mesh.pop("weights")!=[0.]*len(keys)
            or mesh["extras"].pop("targetNames")!=[f"Correction.{i:02}" for i in range(len(keys))]
            or any(set(t)!={"POSITION","NORMAL"} for t in keys)):
        raise ValueError("Unexpected shape targets")
    ids=[t[key] for t in keys for key in ("POSITION","NORMAL")]+[track["output"]]
    if ids!=list(range(ids[0],len(tree["accessors"]))):raise ValueError("Interleaved accessors")
    views=[tree["accessors"][i]["bufferView"] for i in ids]
    if views!=list(range(views[0],len(tree["bufferViews"]))):raise ValueError("Interleaved buffer views")
    cut=span(tree,views[0])[0]
    if (cut%4 or any(span(tree,i)[1]>cut for i in range(views[0]))
            or any(item["bufferView"]>=views[0] for item in tree["accessors"][:ids[0]]+tree["images"])
            or any(track["input"]>=ids[0] or track["output"]>=ids[0] for track in clip["samplers"])
            or any(i>=ids[0] for i in [*part["attributes"].values(),part["indices"]])
            or tree["skins"][0]["inverseBindMatrices"]>=ids[0]):
        raise ValueError("Overlapping rig or atlas")
    del tree["accessors"][ids[0]:]
    del tree["bufferViews"][views[0]:]
    tree["buffers"][0]["byteLength"]=cut
    return binary[:cut]


def rebuild(source,dest,mesh,scale,q):
    tree,raw=read_glb(source)
    raw=strip(tree,raw)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        base=Path(tmp)/"skeleton.glb"
        save_glb(tree,raw,base)
        write_shapes(base,dest,scale,mesh,q,phase_schedule(len(q),len(q)))
        verify_extension(base,dest)
    out,buf=read_glb(dest)
    clip,=out["animations"]
    got=accessor(out,buf,clip["samplers"][-1]["output"]).reshape(len(q)+1,len(q))
    if not np.array_equal(got,np.eye(len(q))[np.arange(len(q)+1)%len(q)]):
        raise ValueError("Phase channel mismatch")


def prior(check,row,original,current,active):
    seed=check["phase_reference"]
    folder=output_folder(seed["version"],row[0])
    record=read(folder/"result.json")
    files=record["files"]
    if (seed["record"]!=sha(folder/"result.json") or seed["digest"]!=files["walk.glb"]
            or record["source"]!=row[-1] or record["rig"]!=check["rig"]
            or not {"walk.glb","correction.npz","scores.json"}.issubset(files)
            or any(sha(folder/f)!=h for f,h in files.items())):
        raise ValueError("Stale phase reference")
    with np.load(folder/"correction.npz") as p:
        w=original["weights"]
        if (not all(np.array_equal(p[k],original[k]) for k in ("base","scale","weights"))
                or not np.array_equal(p["shape"][:,~active],original["shape"][:,~active])
                or not np.array_equal(current["weights"],phase_schedule(len(w),len(current["shape"])))):
            raise ValueError("Unmatched phase basis")
        displacement=np.linalg.norm(p["points"]-current["points"],axis=-1).max()
        if not (abs(displacement-check["maximum"])<.0001 and displacement<=check["cap"]+.0002):
            raise ValueError("Unbounded pose update")
    return folder