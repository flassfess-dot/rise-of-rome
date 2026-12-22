"""Validate and publish the three final basket movements, independently of the earlier GLBs."""
import argparse

import numpy as np
import torch

from night_hull import native
from night_review import playback,pairs
from night_worker import save,sha
from refine_cart_views import Kernels,light
from refine_color import replace_atlas
from refine_deform import replay_error
from refine_export import metrics
from refine_harvest import current,cues,stages,names
from refine_harvest_colour import rays_for,stats,basecoat,paint
from refine_impact import sweep
from refine_orchard import assemble
from refine_silhouette_export import colour_mask,validate_export,dense_import
from refine_silhouette_publish import read,evaluate,check_clock
from refine_source import ROOT,output_folder
from refine_tail_glb import encode
from rig_gltf import read_mesh


def bake(seq,src,dest,chart,ii,rig):
    old,f,u,rgb,_=playback(src/"walk.glb")
    split=chart["split"][:len(u)]
    basket=colour_mask(1024,u,f,np.isin(split,ii))
    r,l=rays_for(seq,old,f,u,rgb)
    before=stats(rgb,r,l,basket)
    del r,l
    xyz,tri,uv,_,_=playback(dest/"surface.glb")
    prior=basecoat(src,output_folder(rig,src.name),chart["side"])
    r,l=rays_for(seq,xyz,tri,uv,prior)
    tex,counts=paint(prior,basket,r)
    replace_atlas(dest/"surface.glb",dest/"walk.glb",tex)
    result=read_mesh(dest/"walk.glb")[-1]
    if not np.array_equal(tex,result):raise ValueError("Check baked texture")
    after=stats(result,r,l,basket)
    for region in ("all","body","basket"):
        a,b=before[region],after[region]
        if b["jumps"]>=a["jumps"] or b["still"]>=a["still"] or b["mae"]>a["mae"]+2.:
            raise ValueError(f"Check {region} colour {a} -> {b}")
    return dict(before=before,after=after,fruit_counts=counts)


def summary(seq,parent,dest,unit):
    dense_import(dest,seq,unit,components=True)
    geo=read(dest/"geometry.json")
    print("Blender",geo["topology"],geo["corrective"],max(geo["crossing_pairs"]),flush=True)
    if (len(geo["crossing_pairs"])!=16*seq.period or max(geo["crossing_pairs"])
            or geo["topology"]["rest_crossing_pairs"] or geo["loop_error_m"]>1.e-5
            or geo["bones"]!=154 or geo["corrective"]["position_error_px"]>.008):
        raise ValueError("Invalid Blender motion")
    lib=native(ROOT)
    data=playback(dest/"walk.glb")
    before=np.asarray(read(parent/"scores.json")["values"])[:,:,1]
    after=np.array([[metrics(a,b) for a,b in pairs(lib,seq,data,30,d)] for d in range(32)])
    values=np.stack([before,after],axis=2)
    if values.shape!=(32,45,2,3):raise ValueError("Expected 1440 paired measurements")
    save(dest/"scores.json",dict(values=values.tolist()))
    return evaluate(values)



def run(k,n,labels,dest,peaks):
    seq,src,p,s,m,ii,fit=current(n,k,labels)
    mesh,skin,pack,chart,meta=assemble(src,s,m,p,ii,fit,peaks)
    dest.mkdir(parents=True,exist_ok=False)
    skin.save(dest/"skin.npz")
    np.savez(dest/"correction.npz",**pack)
    np.savez(dest/"surface.npz",**chart)
    save(dest/"basket.json",dict(read(src/"basket.json"),**meta))
    hits=sweep(k,mesh,skin,pack["shape"],128,keywise=True)
    print(n,"sweep",len(hits),hits[:4],flush=True)
    if len(hits):raise ValueError("Contact between keys")
    original=src/"walk.glb"
    scale=float(pack["scale"])
    encode(original,dest/"surface.glb",mesh,skin,pack["shape"],chart["split"],chart["tri"],chart["uv"],scale)
    texture=bake(seq,src,dest,chart,ii,read(src/"result.json")["rig"])
    torch.cuda.empty_cache()
    validate_export(dest,"walk")
    check_clock(dest/"walk.glb",seq.period,seq.unit)
    gap=replay_error(dest/"walk.glb",mesh,scale,pack["points"])
    print("replay",gap,texture["after"]["all"],flush=True)
    if not gap<.008:raise ValueError("GLB drift")
    result=summary(seq,src,dest,seq.unit)
    print(n,result,flush=True)
    save(dest/"result.json",dict(name=n,parent=src.parent.name,source=sha(original),
        solution=labels,sheet=sha(seq.unit.sheet),summary=result,texture=texture,replay=gap,
        samples=128*seq.period,files={f.name:sha(f) for f in dest.iterdir() if f.is_file()}))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prefix")
    cli.add_argument("dest")
    cli.add_argument("--only",choices=names)
    args=cli.parse_args()
    light()
    k=Kernels()
    labels=stages(args.prefix)
    peaks=cues(k,labels)
    print(peaks,flush=True)
    for n in names:
        if not args.only or n==args.only:
            run(k,n,labels,output_folder(args.dest,n),None if n=="villager_forager" else peaks)