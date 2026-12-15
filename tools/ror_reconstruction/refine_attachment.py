"""Preserve an independently tracked object while refining the surrounding body."""
import json
import numpy as np
from scipy.spatial import cKDTree

from night_hull import native
from night_review import playback
from night_worker import save,sha
from refine_rolling import pieces
from refine_source import ROOT
from rig_gltf import read_mesh


def layout(src):
    kinds=[k for k in ("basket","feature","axle") if (src/(k+".json")).is_file()]
    if len(kinds)!=1 or any((src/k).exists() for k in ("oars.json","drums.json","correction.npz","corrective.json")):
        raise ValueError("Expected one rigid attachment on an uncorrected surface")
    kind=kinds[0]
    if ((src/"wheels.json").is_file()!=(kind=="axle") or
            (src/"detail.json").is_file()!=(kind=="feature")):
        raise ValueError("Missing or incompatible attachment report")
    return kind


def weight(skin,name):
    return ((skin.ids==skin.names.index(name))*skin.weights).sum(1)


def component(mesh,skin,name):
    w=weight(skin,name)
    ids=np.flatnonzero(w>.9999)
    if not len(ids) or np.any((w>.0001)&(w<=.9999)):
        raise ValueError("Mixed weights on rigid object")
    if np.ptp((w[mesh.faces]>.9999).astype(int),axis=1).any():
        raise ValueError("Rigid component shares faces with skin")
    return ids


def envelope(points,rigid,radius):
    body=np.setdiff1d(np.arange(points.shape[1]),rigid)
    close=np.zeros(len(body),bool)
    for frame in points:
        dist=cKDTree(frame[rigid]).query(frame[body],distance_upper_bound=radius)[0]
        close|=dist<radius
    return body[close]


def serialized(vertices,rest,scale):
    """Use only the original GLB float32 coordinates, preserving every encoded bit."""
    quantized=rest.astype(float)/scale
    dist,ids=cKDTree(quantized).query(vertices)
    result=quantized[ids]
    if (dist.max()>.0001 or len(np.unique(ids))!=len(vertices) or
            not np.array_equal((result*scale).astype(np.float32),rest[ids].astype(np.float32))):
        raise ValueError("Incompatible rigid geometry")
    return result


def reconcile(src,mesh,skin,rigid,scale):
    """Resolve float rounding near a rigid seam and require both full collision checks."""
    import torch
    from refine_contact import detect
    from refine_contours import Kernels,gpu
    from refine_fold import replay
    k=Kernels()
    f=gpu(mesh.faces,torch.int32)
    hits=detect(k,replay(gpu(mesh.vertices),skin),f)
    if not len(hits):return None
    ids=mesh.faces[hits[:,1:].cpu().numpy()]
    if not np.all(np.isin(ids,rigid)):raise ValueError("Unresolved contact with body")
    rest=read_mesh(src/"walk.glb")[0]
    points=mesh.vertices[rigid]
    saved=serialized(points,rest,scale)
    delta=float(np.linalg.norm(saved-points,axis=1).max())
    mesh.vertices[rigid]=saved
    if (len(detect(k,replay(gpu(mesh.vertices),skin),f)) or
            len(detect(k,gpu(mesh.vertices*scale)[None],f))):
        raise ValueError("Actual rigid clip is not clean")
    return dict(pairs=len(hits),rounding_px=delta,remaining=0)


def setup(seq,src,mesh,skin):
    kind=layout(src)
    info=json.loads((src/(kind+".json")).read_bytes())
    if info["meters_per_pixel"]!=seq.orbit.meters_per_pixel:raise ValueError("Wrong scale")
    if kind=="axle":
        joints=["Wheel.R","Wheel.L"]

    else:joints=[info["joint"]]
    groups=[component(mesh,skin,j) for j in joints]
    rigid=np.unique(np.concatenate(groups))
    actual=reconcile(src,mesh,skin,rigid,info["meters_per_pixel"]) if kind=="basket" else None
    positions=skin.points(mesh.vertices)
    guard=envelope(positions,rigid,1.8)
    if kind=="basket":
        n=info["basket_vertices"]
        grip=weight(skin,info["grip_joint"])
        if n!=len(rigid) or not np.any(grip>.975) or np.any(grip[rigid]>.0001):
            raise ValueError("Wrong grasp")
        guard=np.union1d(guard,np.flatnonzero(grip>.975))
        guard=np.union1d(guard,[info["palm"]])
    if kind=="feature":
        path=np.load(src/"line-fit.npy")
        if (len(rigid)!=info["vertices"] or not np.array_equal(rigid,np.arange(len(mesh.vertices))[-len(rigid):])
                or path.shape!=(seq.period,2,3) or not np.allclose(path,positions[:,-2:],rtol=0.,atol=.0002)):
            raise ValueError("Trajectory mismatch")
        if "Detail.Support" in skin.names:
            guard=np.union1d(guard,np.flatnonzero(weight(skin,"Detail.Support")>.85))
    if kind=="axle" and "Detail.Frame" in skin.names:
        # The chassis shares some weights with the driver. Protect both sides of that seam.
        guard=np.union1d(guard,np.flatnonzero(weight(skin,"Detail.Frame")>0.))
    if kind=="axle" and info["horse_vertices"]:
        from refine_carriage import horse_parts
        horses=horse_parts(mesh,skin,seq.unit.name)
        if [len(h.vertices) for h in horses[:2]]!=info["horse_vertices"]:raise ValueError("Wrong horse pair")
    locked=np.union1d(rigid,guard)
    if len(locked)>=len(mesh.vertices):raise ValueError("No body region left")
    data=dict(kind=kind,info=info,positions=positions[:,locked],vertices=mesh.vertices[locked],
              joints=joints,counts=list(map(len,groups)),rigid=rigid,locked=locked,serialized=actual)
    return data


def trajectory(src,positions,vertices,scale):
    path=src/"walk.glb"
    rest=read_mesh(path)[0]/scale
    dist,ids=cKDTree(rest).query(vertices)
    if dist.max()>.0004 or len(np.unique(ids))!=len(vertices):raise ValueError("Rigid vertices changed")
    frames=playback(path)[0][:,ids]/scale
    if frames.shape!=positions.shape:raise ValueError("Incompatible animation keys")
    return float(np.linalg.norm(frames-positions,axis=2).max())


def split_team(mesh,sizes):
    """Subdivisions append vertices and preserve every original vertex index."""
    if len(sizes)!=2 or min(sizes)<1 or sum(sizes)>=len(mesh.vertices):raise ValueError("Invalid pair")
    indices=pieces(mesh)
    groups=[]
    for lo,hi in zip((0,sizes[0]),(sizes[0],sum(sizes))):
        group,=[part for part in indices if lo in part]
        if not np.array_equal(np.sort(group[group<sum(sizes)]),np.arange(lo,hi)):
            raise ValueError("Horses no longer separate")
        groups.append(group)
    groups.append(np.setdiff1d(np.arange(len(mesh.vertices)),np.concatenate(groups)))
    out=[]
    for group in groups:
        faces=np.where(np.isin(mesh.faces[:,0],group))[0]
        part=mesh.submesh([faces],append=True,repair=False)
        if len(part.vertices)!=len(group) or not part.is_volume:raise ValueError("Broken team topology")
        out.append(part)
    return out


def named_team(mesh,sizes,groups):
    """Match complete horse components after a recut that reorders vertices."""
    if len(groups)!=2 or list(map(len,groups))!=list(sizes):raise ValueError("Wrong horse count")
    parts=[]
    labels=np.zeros(len(mesh.vertices),int)
    for i,ids in enumerate(groups,1):
        ids=np.asarray(ids)
        if labels[ids].any() or len(np.unique(ids))!=len(ids):raise ValueError("Duplicate horse")
        labels[ids]=i
    if np.ptp(labels[mesh.faces],axis=1).any():raise ValueError("Bridge across team")
    for i in [1,2,0]:
        faces=np.flatnonzero(labels[mesh.faces[:,0]]==i)
        m=mesh.submesh([faces],append=True,repair=False)
        if (len(m.vertices)!=np.sum(labels==i) or not m.is_volume
                or (i and m.body_count!=1)):raise ValueError("Broken team")
        parts.append(m)
    if parts[0].bounds[1,0]>=parts[1].bounds[0,0]:raise ValueError("Horses overlap")
    return parts


def audit(seq,src,prev,dest,mesh,skin,plan,shapes):
    kind,info=plan["kind"],plan["info"].copy()
    locked=plan["locked"]
    if np.any(shapes[:,locked]) or not np.array_equal(mesh.vertices[locked],plan["vertices"]):
        raise ValueError("Locked vertices changed")
    scale=seq.orbit.meters_per_pixel
    old=plan.get("original",plan)
    errors=[trajectory(src,old["positions"],old["vertices"],scale),
            trajectory(dest,plan["positions"],plan["vertices"],scale)]
    if not max(errors)<=.008:raise ValueError("Motion changed")
    if kind=="feature":
        from refine_thin import evaluate
        path=np.load(src/"line-fit.npy")
        np.save(dest/"line-fit.npy",path)
        region=json.loads((src/"detail.json").read_bytes())
        before,after=evaluate(native(ROOT),seq,path,prev,dest)
        if before!=region["before"]:raise ValueError("Reference region changed")
        save(dest/"detail.json",dict(radius=region["radius"],before=before,after=after))
    if kind=="basket":
        info["body_vertices"]=len(mesh.vertices)-info["basket_vertices"]
        info["body_faces"]=len(mesh.faces)-int(np.isin(mesh.faces[:,0],plan["rigid"]).sum())
    if kind=="axle":
        from refine_carriage import profile
        if info["horse_vertices"]:
            from refine_team import validate_separation
            horses=(named_team(mesh,info["horse_vertices"],plan["horse_groups"]) if "horse_groups" in plan
                    else split_team(mesh,info["horse_vertices"]))
            info["horse_vertices"]=[len(h.vertices) for h in horses[:2]]
            validate_separation(dest,horses,scale)
        result=profile(seq,prev,dest)
        if plan.get("section"):
            plan["section"].update(mae=result["profile_mae_after"],coverage=result["refined"]["coverage"])
    save(dest/(kind+".json"),info)
    return dict(kind=kind,joints=plan["joints"],counts=plan["counts"],rigid=len(plan["rigid"]),
                locked=len(locked),frames=seq.period,errors_px=errors,maximum_px=0.,serialized=plan["serialized"],section=plan.get("section"),
                source=sha(src/"walk.glb"),output=sha(dest/"walk.glb"))


def frozen_groups(mesh,skin,shape,item):
    """Previous fixed vertices are exactly zero in all shape keys. Keep any extra zeros too."""
    groups=[component(mesh,skin,joint) for joint in item["joints"]]
    rigid=np.unique(np.concatenate(groups))
    locked=np.flatnonzero(~np.any(shape,axis=(0,2)))
    if (shape.ndim!=3 or shape.shape[1:]!=mesh.vertices.shape or not len(shape)
            or not np.isfinite(shape).all() or list(map(len,groups))!=item["counts"]
            or len(rigid)!=item["rigid"] or len(rigid)!=sum(item["counts"])
            or not 0<len(rigid)<=item["locked"]<=len(locked)<len(mesh.vertices)
            or not np.all(np.isin(rigid,locked))):
        raise ValueError("Rigid component or fixed controls changed")
    return rigid,locked


def frozen_plan(seq,src,mesh,skin,shape,points,item,digest):
    """Recover the locked vertices from the validated corrected mesh, without renumbering."""
    kind=item["kind"]
    if (kind not in ("feature","axle","basket") or item["output"]!=digest or item["maximum_px"]!=0.
            or item["frames"]!=seq.period or len(item["errors_px"])!=2 or not max(item["errors_px"])<=.008):
        raise ValueError("Missing or stale attachment proof")
    info=json.loads((src/(kind+".json")).read_bytes())
    joints=["Wheel.R","Wheel.L"] if kind=="axle" else [info["joint"]]
    if joints!=item["joints"] or info["meters_per_pixel"]!=seq.orbit.meters_per_pixel:
        raise ValueError("Different attachment")
    rigid,locked=frozen_groups(mesh,skin,shape,item)
    if kind=="basket" and info["basket_vertices"]!=len(rigid):raise ValueError("Basket mismatch")
    if kind=="feature" and info["vertices"]!=len(rigid):raise ValueError("Line mismatch")
    return dict(kind=kind,info=info,positions=points[:,locked],vertices=mesh.vertices[locked],
                joints=joints,counts=item["counts"],rigid=rigid,locked=locked,serialized=None)