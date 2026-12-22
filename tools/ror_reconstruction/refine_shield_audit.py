"""Verify the detached shell and grip on the exported asset and its Blender replay."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from night_review import playback
from night_worker import sha
from rig_gltf import read_glb, accessor, read_mesh
from refine_shield_fit import OUT,SOURCE,DIGEST,LAB


def check():
    target=OUT/"walk.glb"
    tree,raw=read_glb(target)
    rig,=tree["skins"]
    prim,=tree["meshes"][0]["primitives"]
    a=prim["attributes"]
    joints=accessor(tree,raw,a["JOINTS_0"])
    w=accessor(tree,raw,a["WEIGHTS_0"])
    names=[tree["nodes"][node]["name"] for node in rig["joints"]]
    joint=names.index("Shield.L")
    wrist=names.index("Hand.Grip.L")
    v,_,f,*_=read_mesh(target)
    parts=np.load(OUT/"parts.npz")
    split=int(parts["plate_start"])
    body,plate=np.unique(f[:split]),np.unique(f[split:])
    hand=np.unique(f[(parts["types"]>=300000)&(parts["types"]<500000)])
    if len(np.intersect1d(body,plate)) or not len(plate) or not len(hand):
        raise ValueError("Shared grip and shield vertices")
    for group,idx in ((plate,joint),(hand,wrist)):
        if not np.all(joints[group,0]==idx) or not np.all(w[group,0]==1):
            raise ValueError("Wrong link weights")
    if any(np.any(accessor(tree,raw,morph["POSITION"])[plate]) for morph in prim["targets"]):
        raise ValueError("Non-rigid shield corrective")
    q=playback(target)[0]
    x=v[plate].astype(float)
    grip=[]
    rigid=[]
    for p in q:
        y=p[plate].astype(float)
        rot=Rotation.align_vectors(y-y.mean(0),x-x.mean(0))[0].as_matrix()
        residual=(v-x.mean(0))@rot.T+y.mean(0)-p
        rigid.append(float(np.linalg.norm(residual[plate],axis=1).max()))
        grip.append(float(np.linalg.norm(residual[hand],axis=1).max()))
    if max(rigid+grip)>1.e-5:raise ValueError("Grip drift")
    def read(name):
        return json.loads((OUT/name).read_bytes())
    selection,valid,geometry,score=[read(n+".json") for n in ("selection","validation","geometry","quality")]
    topo=geometry["topology"]
    hits=geometry["crossing_pairs"]
    if (len(hits)!=16*len(q) or any(hits) or geometry["loop_error_m"]>1.e-5 or
        len(topo["component_vertices"])!=2 or topo["boundary_edges"] or topo["edges_over_two_faces"] or
        topo["rest_area_under_1e-12_m2"] or topo["rest_crossing_pairs"]):
        raise ValueError("Topology or motion regression")
    if valid["issues"]["numErrors"] or valid["issues"]["numWarnings"]:
        raise ValueError("glTF validation failed")
    winner=selection["winner"]
    if (selection["source"]!=sha(SOURCE) or selection["source"]!=DIGEST or
        sha(LAB/"p3_zup_picks.npz")!=selection["proposals"] or sha(target)!=score["target"] or
        score["source"]!=DIGEST or selection["observations"]!=score["frames"] or
        selection["leave_one_out"]!=[winner]*32):
        raise ValueError("Mismatched evidence")
    result=dict(source=DIGEST,target=score["target"],winner=selection["candidates"][winner],
                proxy_iou=selection["scores"][winner],views=32,phases=len(q),bones=len(names),
                faces=len(f),plate_faces=len(f)-split,topology=topo,loop_error_m=geometry["loop_error_m"],
                checked_subframes=len(hits),crossings=sum(hits),max_rigid_error_m=max(rigid),
                max_grip_drift_m=max(grip),silhouette_iou=[k[0] for k in score["full_mean"]],
                rgb_mae=[k[1] for k in score["full_mean"]])
    print("Rigid error",max(rigid),"grip drift",max(grip),"plate faces",len(f)-split)
    (OUT/"audit.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    return result


if __name__=="__main__":
    check()
