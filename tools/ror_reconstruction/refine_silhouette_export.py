"""Rebuild the colour atlas of the moving regions, preserving rigid parts and their materials."""
import argparse
import shutil
import subprocess
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

from audit_export import validate
from night_worker import BLENDER,HERE,VALIDATOR,sha,save
from night_hull import native
from night_review import playback,pairs
from refine_asset_diagnose import entries
from refine_cart_publish import colour_view,pixels,install,span
from refine_cart_views import light
from refine_color import samples,refine
from refine_coverage import update_shapes
from refine_deform import replay_error
from refine_export import metrics
from refine_polish import load_surface
from refine_silhouette_fit import editable,inputs,read
from refine_source import ROOT,ASSETS,discover,output_folder
from rig_gltf import read_glb,save_glb,read_mesh,accessor


def linked(source,target,*,frame=None):
    # Repack only the base-colour image and corrective POSITION/NORMAL streams.
    # Byte-compare every other accessor, including joints, skin weights and time.
    ref,before=read_glb(source)
    result,after=read_glb(target)
    mutable={a for mesh in ref["meshes"] for p in mesh["primitives"]
             for shape in p["targets"] for a in shape.values()}
    if frame is not None:
        from refine_pitch_glb import channel_ids
        reference,payload=read_glb(frame)
        channels,_=channel_ids(reference)
        current,_=channel_ids(result)
        for key,j in current.items():
            if not np.array_equal(accessor(reference,payload,channels[key]),accessor(result,after,j)):
                raise ValueError("Different carriage motion")
            mutable.add(j)
    for key in ("meshes","nodes","skins","animations","samplers","materials","textures","images","scenes"):
        if ref.get(key)!=result.get(key):raise ValueError("Changed "+key)
    if len(result["accessors"])!=len(ref["accessors"]):raise ValueError("Accessor count")
    for j in range(len(ref["accessors"])):
        if j in mutable:continue
        if not np.array_equal(accessor(ref,before,j),accessor(result,after,j)):
            raise ValueError(f"Fixed data changed at {j}")
    for img in ref["images"]:
        j=img["bufferView"]
        if j==colour_view(ref):continue
        a,b=span(ref,j)
        c,d=span(result,j)
        if before[a:b]!=after[c:d]:raise ValueError("Changed secondary material map")


def colour_mask(size,uv,faces,chosen):
    """Cover every possible bilinear footprint of a protected triangle.

    The integer bounding box is deliberately conservative, including tiny islands
    which would disappear if rasterized only at texel centres.
    """
    t=uv[faces].astype(float)*(size-1)
    lo=np.floor(t.min(1)).astype(int).clip(0,size-2)
    hi=(np.floor(t.max(1)).astype(int)+2).clip(2,size)
    def cover(which):
        mask=np.zeros((size+1,size+1),np.int32)
        a,b=lo[which].T
        c,d=hi[which].T
        for y,x,change in ((b,a,1),(d,c,1),(d,a,-1),(b,c,-1)):
            np.add.at(mask,(y,x),change)
        return mask.cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32)[:-1,:-1]>0
    active=chosen[faces].all(1)
    keep=cover(~active)
    allow=cover(active)&~keep
    if not allow.any():raise ValueError("No visible editable atlas")
    return allow


def bake(seq,src,dest,parent,cart,mesh,active,guide=None):
    data=dest/"surface.glb"
    xyz,_,faces,uv,base=read_mesh(data)
    if cart:base=pixels(*read_glb(parent/"assembly.glb"))
    gap,weld=cKDTree(mesh.vertices).query(xyz/seq.orbit.meters_per_pixel)
    if gap.max()>.0004 or len(np.unique(weld))!=len(mesh.vertices):raise ValueError("Check seam")
    allow=colour_mask(len(base),uv,faces,active[weld])
    if cart:
        clean=pixels(*read_glb(parent/"cart.glb"))
        allow&=np.all(clean==base,axis=2)
    seed=base
    edit=allow
    if guide is not None:
        # Keep the previous atlas outside the mobile region of the driver, including
        # the horse, floor and inner lining. The split cart uses its own lining.
        seed=pixels(*read_glb(guide/"assembly.glb"))
        if not np.array_equal(seed[~allow],base[~allow]):raise ValueError("Check prior protected colours")
        with np.load(src/"standing.npz") as p:driver=active&(p["roles"]=="Driver")
        edit=allow&colour_mask(len(base),uv,faces,driver[weld])
        if not edit.any():raise ValueError("No visible driver")
    rays,raw=samples(seq,30,data,rows=seq.period,cap=seq.period*32*seq.orbit.canvas_size**2)
    if raw.shape!=base.shape:raise ValueError("Different colour charts")
    # Keep rays which can influence at least one editable texel.
    mask=torch.as_tensor(edit,device=rays.device)
    size=len(base)
    selected=[]
    for block in rays.split(500000):
        x,y=(block[:,:2]*(size-1)).long().clamp(0,size-2).T
        selected.append(block[mask[y,x]|mask[y+1,x]|mask[y,x+1]|mask[y+1,x+1]])
    rays=torch.cat(selected)
    del selected
    if guide is None:
        limit=22
        proposed=refine(base,rays,passes=52,diffusion=.04,anchor=.002,robust_floor=1.6)
    else:
        limit=35
        proposed=refine(seed,rays,passes=128,diffusion=.015,anchor=.0005,robust_floor=.60)
    count=len(rays)
    tex=seed.copy()
    tex[edit]=base[edit]+np.clip(proposed[edit].astype(int)-base[edit],-limit,limit)
    if guide is not None:
        from refine_silhouette_integer import integer_fit
        tex=integer_fit(tex,rays,edit,base,limit,passes=3)
        if not np.array_equal(tex[~edit],seed[~edit]):raise ValueError("Changed protected atlas")
    del rays
    torch.cuda.empty_cache()
    file=dest/"walk.glb"
    install(data,file,raw,tex,allow|(raw!=base).any(2))
    if not np.array_equal(pixels(*read_glb(file))[~allow],base[~allow]):
        raise ValueError("Repainted protected texels")
    if (src/"correction.npz").is_file():
        linked((src if cart else parent)/"walk.glb",file)
    else:
        from refine_silhouette_basis import verify_extension
        verify_extension(src/"walk.glb",data)
        linked(data,file)
    report=dict(observed=count,pixels=int(np.any(tex!=base,axis=2).sum()),limit=limit)
    if guide is not None:
        report.update(previous=sha(guide/"assembly.glb"),driver_pixels=int(np.any(tex!=seed,axis=2).sum()),
                      permitted=int(edit.sum()),integer=True)
    return report,base,tex,allow


def validate_export(folder,file):
    proof=validate(folder/(file+".glb"),VALIDATOR,folder/(file+".validation.json"))
    if proof["numWarnings"] or proof["numErrors"]:raise ValueError("Invalid glTF "+file)


def run_blender(file,*args):
    execute=[str(BLENDER),"--background","--factory-startup","--threads","2","--python-exit-code",
             "1","--python",str(HERE/file),"--",*map(str,args)]
    r=subprocess.run(execute,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding="utf-8",errors="replace")
    if r.returncode:raise ValueError(r.stdout[-2000:])


def dense_import(dest,seq,unit):
    if dest.name=="trireme" or any((dest/f).is_file() for f in ("axle.json","basket.json","feature.json")):
        run_blender("night_check.py",dest,seq.period,unit.ms,16)
        return
    import tempfile
    from refine_contact import detect
    from refine_contours import Kernels,gpu
    from refine_motion import inspect
    steps=16
    with tempfile.TemporaryDirectory(prefix="import_",dir=ROOT) as folder:
        from pathlib import Path
        work=Path(folder)
        run_blender("refine_silhouette_blender.py",dest,work,seq.period,unit.ms,steps)
        data=read(work/"partial.json")
        k=Kernels()
        f=gpu(np.load(work/"faces.npy"),torch.int32)
        frames=np.load(work/"positions.npy",mmap_mode="r")
        if len(frames)!=seq.period*steps or len(data["blender_keys"])!=seq.period:
            raise ValueError("Incomplete Blender samples")
        hits=[]
        for start in range(0,len(frames),48):
            found=detect(k,gpu(frames[start:start+48]),f)
            if len(found):hits.extend((start+found[:,0]).unique().cpu().tolist())
        n=len(frames)
        del frames
        times=[t*8 for t in sorted(set(hits))]
        observed=inspect(dest,unit.ms,times)
        if [t for t,count in observed]!=times or any(count for t,count in observed):
            raise ValueError("Blender contact after interpolation")
        data.update(imported_gpu_samples=n,blender_recheck=observed,crossing_pairs=[0]*n)
        save(dest/"geometry.json",data)


def assembly(src,dest,parent,old,new,allow,unit,*,frame=None):
    from refine_assembly import reindex
    from refine_detach import publish
    from refine_cart_publish import stage
    if frame is not None:
        if parent!=src or frame!=dest/"walk.glb":raise ValueError("Unverified frame")
        parts=origin=src
    else:
        parts,origin,_=stage(read(parent/"colour.json")["previous"],src.name)
    if origin!=src:raise ValueError("Changed assembly")
    record=read(parts/"parts.json")
    with np.load(parts/"groups.npz") as pack:
        labels=pack["group"][pack["weld"]]
    parts_list=record["parts"]
    scene,raw=read_glb(dest/"walk.glb")
    binary,_=reindex(scene,raw,labels,[v["name"] for v in parts_list])
    out=dest/"assembly.glb"
    save_glb(scene,binary,out)
    linked(parent/"assembly.glb",out,frame=frame)
    validate_export(dest,"assembly")
    if not np.array_equal(pixels(scene,binary),new):raise ValueError("Check assembled base colour")
    save(dest/"parts.json",dict(parts=parts_list,source=sha(dest/"walk.glb"),output=sha(out)))
    for path in [src/"standing.npz",parts/"groups.npz"]:shutil.copyfile(path,dest/path.name)
    rig=read(src/"standing.json")
    save(dest/"standing.json",{k:rig[k] for k in ("hitch","braces","overhang","posts") if k in rig})
    run_blender("refine_assembly_blender.py",dest,dest,unit.ms)
    evidence=read(dest/"assembly.json")
    if (evidence["minimum"]<=40. or evidence["sole"]!=40 or evidence["max_error"]>=.008
            or len(evidence["values"])!=46):raise ValueError("Check driver support")
    split=read(parent/"split.json")["objects"]
    if any(sha(parent/(key+".glb"))!=split[key]["sha256"] for key in ("cart","driver")):
        raise ValueError("Stale separate models")
    clean=pixels(*read_glb(parent/"cart.glb"))
    if np.any(old[allow]!=clean[allow]):raise ValueError("Static lining included in correction")
    clean[allow]=new[allow]
    proof={}
    for stem,atlas in (("driver",new),("cart",clean)):
        proof[stem]=publish(dest,stem,scene,binary,atlas)
        linked(parent/(stem+".glb"),dest/(stem+".glb"),frame=frame)
    save(dest/"split.json",dict(objects=proof,source=sha(out)))
    run_blender("refine_detach_blender.py",dest,dest,unit.ms)

def export(row,unit,solution,dest):
    begin=time.monotonic()
    name=unit.name
    def log(*a):print(name,round(time.monotonic()-begin,1),*a,flush=True)
    src,seq,cart=inputs(row,unit)
    parent=output_folder(row[1],name)
    check=read(solution/"fit.json")
    scale=seq.orbit.meters_per_pixel
    mesh=load_surface(src,scale)
    if (check["source"]!=row[-1] or check["correction"]!=sha(solution/"correction.npz")
            or check["original"]!=sha(src/"walk.glb") or check["samples"]!=seq.period*128):
        raise ValueError("Incompatible input")
    existing=(src/"correction.npz").is_file()
    if existing:
        with np.load(src/"correction.npz") as pack:original=dict(pack)
    else:
        from refine_silhouette_basis import initialize,STATIC
        original,allowed=initialize(src,mesh,scale)
    with np.load(solution/"correction.npz") as current:
        q,proposed=current["shape"],current["points"]
        initial=original["shape"]
        roles=None
        if cart:
            with np.load(src/"standing.npz") as stored:roles=stored["roles"]
        if existing:allowed=editable(mesh.vertices,original["points"],initial,roles)
        elif name in STATIC and np.any(q!=q[:1]):raise ValueError("Shape must remain static")
        if (not all(np.array_equal(original[k],current[k]) for k in ("base","scale","weights"))
                or not np.array_equal(q[:,~allowed],initial[:,~allowed])
                or np.max(abs(proposed[:,~allowed]-original["points"][:,~allowed]),initial=0.)>.001):
            raise ValueError("Protected regions changed")
    dest.mkdir(parents=True,exist_ok=False)
    for f in ("axle.json","basket.json","feature.json"):
        if (src/f).is_file():shutil.copyfile(src/f,dest/f)
    shutil.copyfile(solution/"correction.npz",dest/"correction.npz")
    if existing:
        update_shapes((src if cart else parent)/"walk.glb",dest/"surface.glb",mesh,scale,initial,q)
    else:
        from refine_correct_glb import write_shapes
        write_shapes(src/"walk.glb",dest/"surface.glb",scale,mesh,q,original["weights"])
    replay=replay_error(dest/"surface.glb",mesh,scale,proposed)
    if replay>.008:raise ValueError("GLB playback failed")
    log("verified surface",replay)
    guide=None
    if "atlas_parent" in check:
        guide=output_folder(check["atlas_parent"],name)
        source=read(guide/"result.json")
        if (not cart or source["source"]!=row[-1] or check["registered"]!=sha(guide/"assembly.glb")
                or check["overlay"]!=sha(solution/"projected.npy")
                or any(sha(guide/f)!=v for f,v in source["files"].items())):
            raise ValueError("Different driver reference")
    texture,old,new,mask=bake(seq,src,dest,parent,cart,mesh,allowed,guide)
    log("colour",texture)
    validate_export(dest,"walk")
    if check.get("rigid_check"):
        from refine_impact import confirm_rigid
        confirm_rigid(dest,unit.ms,check)
        save(dest/"rigid.json",check["rigid_check"])
    dense_import(dest,seq,unit)
    geo=read(dest/"geometry.json")
    if (len(geo["crossing_pairs"])!=16*seq.period or max(geo["crossing_pairs"])
            or geo["topology"]["rest_crossing_pairs"] or geo["loop_error_m"]>1.e-5
            or geo["bones"]!=int(row[2]) or geo["corrective"]["position_error_px"]>.008):
        raise ValueError("Invalid Blender motion")
    log("verified in Blender",len(geo["crossing_pairs"]))
    if cart:
        assembly(src,dest,parent,old,new,mask,unit)
        log("all pieces ready")
    lib=native(ROOT)
    data=playback(dest/"walk.glb")
    before=np.asarray(read(src/"scores.json")["values"])[:,:,1].copy()
    if cart:
        from refine_cart_palette_review import painted
        before[:,:,2]=painted(parent,name)[1][:,:,1]
    result=np.array([[metrics(a,b) for a,b in pairs(lib,seq,data,30,d)] for d in range(32)])
    if not np.allclose([before[:,:,0].mean()*100,before[:,:,0].min()*100,before[:,:,2].mean()],
                       [float(row[j]) for j in (4,5,7)],atol=.000006,rtol=0.):
        raise ValueError("Reference score mismatch")
    if guide is not None:
        if not np.array_equal(result[:,:,0],np.load(solution/"projected.npy")):
            raise ValueError("Post-export silhouette mismatch")
        compare=np.asarray(read(guide/"scores.json")["values"])[:,:,1]
        if (result[:,:,0]<compare[:,:,0]).any():raise ValueError("Driver regression")
    delta=result-before
    def stats(r):
        score=r[:,:,0]
        return dict(mean=float(score.mean()),lowest=float(score.min()),mae=float(r[:,:,2].mean()),
                    legs=float(r[[0,16],:,1].mean()),above=int((score>=.99).sum()))
    summary=dict(before=stats(before),after=stats(result),better=int((delta[:,:,0]>0).sum()),
                 worse=int((delta[:,:,0]<0).sum()),worst_change=float(delta[:,:,0].min()),
                 better_rgb=int((delta[:,:,2]<0).sum()))
    save(dest/"scores.json",dict(values=np.stack([before,result],2).tolist()))
    info=dict(name=name,source=row[-1],rig=src.parent.name,parent=row[1],fit=sha(solution/"fit.json"),
              summary=summary,texture=texture,replay=replay,seconds=time.monotonic()-begin,
              files={p.name:sha(p) for p in dest.iterdir() if p.is_file()})
    save(dest/"result.json",info)
    log("replayed",summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("baseline")
    parser.add_argument("solution")
    parser.add_argument("output")
    parser.add_argument("names",nargs="+")
    args=parser.parse_args()
    light()
    units=discover(ASSETS)
    cases={row[0]:row for row in entries(args.baseline)[1]}
    for name in args.names:
        row=cases[name]
        dest=output_folder(args.output,name)
        solution=output_folder(args.solution,name)
        if dest.exists():
            proof=read(dest/"result.json")
            if (proof["source"]!=row[-1] or proof["fit"]!=sha(solution/"fit.json")
                    or any(sha(dest/f)!=h for f,h in proof["files"].items())):
                raise ValueError("Mismatched prior export")
            print("already exported",name,flush=True)
            continue
        export(row,units[name],solution,dest)
        torch.cuda.empty_cache()