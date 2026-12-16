"""Audit the re-imported pilot clip and measure full native projections against the SLP."""
import argparse
import json
import numpy as np

from night_hull import native
from night_review import pairs
from night_worker import save,sha
from refine_cart_views import light
from refine_export import metrics
from refine_pilot_mesh import load,PILOTS,pilotpath,pilot_mesh,SCALE
from refine_pilot_glb import bake,texture_space
from refine_silhouette_export import dense_import,validate_export
from refine_silhouette_publish import check_clock,evaluate,accept
from refine_source import ROOT,output_folder


def measure(lib,seq,angle,before,after):
    if any(len(data[0])!=seq.period for data in (before,after)):
        raise ValueError("Check sequence length")
    z=np.empty((32,seq.period,2,3))
    for d in range(32):
        for j,data in enumerate((before,after)):
            z[d,:,j]=[metrics(a,b) for a,b in pairs(lib,seq,data,angle,d)]
    return z


def publish(n,src,dest):
    seq,m,sk,split,f,uv,image=load(n)
    angle=PILOTS[n][2]
    with np.load(src/"fit.npz") as p:
        shape,points=p["q"],p["points"]
    passes=json.loads((src/"passes.json").read_bytes())
    last=passes[-1]
    if (last["rate"]!=128 or last["contacts"] or last["bad_f"] or last["bad_e"] or
            last["acceleration"]>.65 or last["support"]>.30):
        raise ValueError("Unresolved deformation")
    if n=="priest":
        from refine_pilot_robe import rebase,locked
        staff,_=locked(sk,m)
        if np.ptp(shape[:,staff],axis=0).max()>1.e-6:
            raise ValueError("Check staff rigidity")
        m,shape=rebase(m,sk,shape)
    dest.mkdir(parents=True,exist_ok=False)
    np.savez(dest/"correction.npz",base=m.vertices,shape=shape,weights=np.eye(seq.period),
             points=points,scale=SCALE)
    sk.save(dest/"skin.npz")
    np.savez(dest/"surface.npz",f=m.faces,tri=f,split=split,uv=texture_space(uv,image)[0])
    data,texture=bake(seq,angle,dest,m,sk,split,f,uv,image,shape,points)
    print(n,texture,flush=True)
    check_clock(dest/"walk.glb",seq.period,seq.unit)
    validate_export(dest,"walk")
    values=measure(native(ROOT),seq,angle,pilot_mesh(n),data)
    summary=evaluate(values)
    print(n,summary,flush=True)
    save(dest/"scores.json",dict(values=values.tolist(),summary=summary))
    dense_import(dest,seq,seq.unit)
    geo=json.loads((dest/"geometry.json").read_bytes())
    if (geo["substeps"]!=16 or len(geo["crossing_pairs"])!=16*seq.period or
            max(geo["crossing_pairs"]) or max(geo["blender_keys"]) or
            geo["bones"]!=len(sk.names) or geo["topology"]["rest_crossing_pairs"]):
        raise ValueError("Imported geometry failed verification")
    print(n,geo["topology"],geo["corrective"],geo["loop_error_m"],flush=True)
    if accept(summary)!="accepted":
        raise ValueError("Different silhouette or colour performance")
    record=dict(name=n,source=sha(pilotpath(n)),parent=PILOTS[n][0],sheet=sha(seq.unit.sheet),
                solution=src.parent.name,fit=sha(src/"fit.npz"),passes=sha(src/"passes.json"),
                checks=last,registration=seq.manifest(),summary=summary,atlas=texture,
                angle=angle,files={f.name:sha(f) for f in dest.iterdir() if f.is_file()})
    save(dest/"result.json",record)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source")
    cli.add_argument("out")
    cli.add_argument("names",nargs="+",choices=PILOTS)
    args=cli.parse_args()
    light()
    for name in args.names:
        publish(name,output_folder(args.source,name),output_folder(args.out,name))