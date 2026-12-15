"""Ease skin corrections around the 3D surfaces supporting a thin moving detail."""
import json
import numpy as np

from night_hull import native
from night_review import playback,pairs
from night_worker import sha
from refine_correct import schedule
from refine_dense import result
from refine_fit import Skin
from refine_source import ROOT
from refine_suite import verified
from refine_thin import detail_region


def changes(seq,src,dest):
    """Measure losses separately from gains on rendered GLBs, even when total recall improves."""
    lib=native(ROOT)
    path=np.load(src/"line-fit.npy")
    models=[playback(k/"walk.glb") for k in (src,dest)]
    lost=[]
    gained=removed=added=0
    for d in range(32):
        basis=seq.orbit.basis(d,30)[:2]
        frames=[pairs(lib,seq,model,30,d) for model in models]
        for p,((im,left),(_,right)) in enumerate(zip(*frames,strict=True)):
            original,a,b=[np.asarray(frame.getchannel("A"))>127 for frame in (im,left,right)]
            area=detail_region(original,*(path[p]@basis.T+seq.orbit.anchor))
            gone=area&a&~b
            new=area&~a&b
            lost.extend((p,d,int(x),int(y)) for y,x in zip(*np.where(original&gone)))
            gained+=int((original&new).sum())
            removed+=int((~original&gone).sum())
            added+=int((~original&new).sum())
    return dict(lost=lost,gained=gained,removed=removed,added=added)


def support_face(uv,faces,xy):
    """Choose the covering triangle with the largest interior margin in the uncorrected pose."""
    tri=uv[faces]-xy
    edges=np.roll(tri,-1,axis=1)-tri
    cross=tri[:,:,0]*edges[:,:,1]-tri[:,:,1]*edges[:,:,0]
    depth=cross/np.maximum(np.linalg.norm(edges,axis=2),1.e-10)
    margin=np.maximum(depth.min(1),-depth.max(1))
    i=margin.argmax()
    if margin[i]<1.e-4:raise ValueError("No stable body support in the subdivided reference")
    return faces[i]


def damp(faces,weights,shapes,seeds):
    """Suppress only the contributing cyclic spline controls, falling off over two edge rings."""
    gain=np.ones(shapes.shape[:2],dtype=shapes.dtype)
    for p,ids in seeds:
        controls=weights[p]>1.e-8
        mask=np.zeros(gain.shape[1],bool)
        mask[ids]=True
        for strength in (0.,.42,.82):
            region=np.ix_(controls,mask)
            gain[region]=np.minimum(gain[region],strength)
            mask[faces[mask[faces].any(1)].ravel()]=True
    return shapes*gain[:,:,None]


def resume(seq,src,prior,mesh,skin,options,split,contacts=False):
    """Reuse only a checked solve on exactly the same geometry, skin and sampling grid."""
    if not verified(prior):raise ValueError("Expected a verified solve")
    def read(key):return json.loads((prior/(key+".json")).read_bytes())
    meta,report,geo=read("corrective"),read("report"),read("geometry")
    digest=report["hashes"]["walk.glb"]
    audit=result(ROOT/"experiments",digest,geo["crossing_pairs"],geo["topology"]["rest_crossing_pairs"])
    if (meta["options"]!=options or meta["split"]!=split or
            meta["parent"]!=dict(version=src.parent.name,hash=sha(src/"walk.glb")) or
            report["registration"]!=json.loads(json.dumps(seq.manifest())) or
            report["angle"]!=30 or not audit or audit["substeps"]!=16 or audit["rest"] or
            (not contacts and audit["peak"]) or "corrective" not in audit):
        raise ValueError("Incompatible reference or solve")
    old=Skin.load(prior/"skin.npz")
    weights=schedule(seq.period,options["knots"])
    with np.load(prior/"surface.npz") as data,np.load(prior/"correction.npz") as pack:
        shapes=pack["shape"]
        if (not np.array_equal(mesh.vertices,data["v"]) or not np.array_equal(mesh.faces,data["f"])
                or not all(np.array_equal(val,vars(old)[key]) for key,val in vars(skin).items())
                or not np.array_equal(mesh.vertices,pack["base"]) or not np.array_equal(weights,pack["weights"])
                or shapes.shape!=(weights.shape[1],*mesh.vertices.shape) or not np.isfinite(shapes).all()
                or float(pack["scale"])!=seq.orbit.meters_per_pixel):
            raise ValueError("Source geometry, skin or controls changed")
    return shapes,read("history"),meta["selected_step"],digest


def recover(seq,src,prior,mesh,skin,plan,options,split,tick):
    shapes,history,best,digest=resume(seq,src,prior,mesh,skin,options,split)
    if (plan["kind"]!="feature" or np.any(shapes[:,plan["locked"]]) or
            not np.array_equal(np.load(src/"line-fit.npy"),np.load(prior/"line-fit.npy"))):
        raise ValueError("Expected the same rigid detail")
    weights=schedule(seq.period,options["knots"])
    before=changes(seq,src,prior)
    tick(("detail change",before))
    if not before["lost"]:raise ValueError("No missing reference support")
    base=skin.points(mesh.vertices)
    body=mesh.faces[~np.isin(mesh.faces,plan["rigid"]).any(1)]
    seeds=[]
    for p,d,x,y in before["lost"]:
        uv=base[p]@seq.orbit.basis(d,30)[:2].T+seq.orbit.anchor
        seeds.append((p,support_face(uv,body,[x,y])))
    eased=damp(body,weights,shapes,seeds)
    count=int(np.any(eased!=shapes,axis=(0,2)).sum())
    if not count:raise ValueError("No movable support")
    info=dict(solve=prior.parent.name,hash=digest,before=before,vertices=count)
    return eased,history,best,info