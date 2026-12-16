"""Export one rig with animated deck, planted driver and separately removable parts."""
import argparse
import shutil
import time
import numpy as np
from scipy.spatial import cKDTree
import torch

from night_hull import native
from night_review import playback,pairs
from night_worker import save,sha
from refine_asset_diagnose import entries
from refine_cart_publish import pixels,install
from refine_cart_views import light
from refine_color import refine,samples
from refine_coverage import update_shapes
from refine_deform import replay_error
from refine_export import metrics
from refine_motion import inspect
from refine_pitch_glb import animate
from refine_polish import load_surface
from refine_silhouette_fit import read
from refine_silhouette_integer import integer_fit
from refine_silhouette_export import linked,assembly,colour_mask,dense_import,validate_export
from refine_silhouette_publish import check_clock,evaluate
from refine_source import ROOT,ASSETS,PixelCentre,discover,output_folder
from rig_gltf import read_glb,read_mesh


def repaint(seq,src,dest,mesh,roles,polished=False,interior=False):
    surface=dest/"surface.glb"
    xyz,_,faces,uv,old=read_mesh(surface)
    if not np.array_equal(old,pixels(*read_glb(src/"assembly.glb"))):raise ValueError("Check original atlas")
    clean=pixels(*read_glb(src/"cart.glb"))
    gap,indices=cKDTree(mesh.vertices).query(xyz/seq.orbit.meters_per_pixel)
    if gap.max()>.0004 or len(np.unique(indices))!=len(mesh.vertices):raise ValueError("Incorrect weld")
    active=np.isin(roles,["Body","Rail","Deck","Upright","Trim","Frame","Brace","Driver","Hitch"])
    if polished:active|=np.char.startswith(roles,"Horse")
    same=np.all(old==clean,axis=2)
    visible=colour_mask(len(old),uv,faces,active[indices])
    allow=visible&same
    wall=colour_mask(len(old),uv,faces,roles[indices]=="Body")
    if interior:allow|=wall
    rays,raw=samples(seq,30,surface,rows=seq.period,cap=seq.period*32*seq.orbit.canvas_size**2)
    if not np.array_equal(raw,old):raise ValueError("Different colour source")
    mask=torch.as_tensor(allow,device=rays.device)
    selected=[]
    for block in rays.split(500000):
        x,y=(block[:,:2]*(len(old)-1)).long().clamp(0,len(old)-2).T
        selected.append(block[mask[y,x]|mask[y+1,x]|mask[y,x+1]|mask[y+1,x+1]])
    rays=torch.cat(selected)
    del selected
    if interior:
        # Keep the independent lining of the empty vehicle intact. For
        # the occupied cabin, use only texels observed in an original view.
        supported=torch.zeros_like(mask)
        for block in rays.split(500000):
            x,y=(block[:,:2]*(len(old)-1)).long().clamp(0,len(old)-2).T
            for i,j in [(0,0),(0,1),(1,0),(1,1)]:supported[y+i,x+j]=True
        allow&=same|supported.cpu().numpy()
    proposed=refine(old,rays,passes=100,diffusion=.02,anchor=.002,robust_floor=.88)
    count=len(rays)
    tex=old.copy()
    tex[allow]=old[allow]+np.clip(proposed[allow].astype(int)-old[allow],-22,22)
    if interior:
        use=allow&wall
        tex[use]=old[use]+np.clip(proposed[use].astype(int)-old[use],-62,62)
    tex=integer_fit(tex,rays,allow,old,62 if interior else 22,passes=2)
    if interior:
        outside=allow&~wall
        tex[outside]=old[outside]+np.clip(tex[outside].astype(int)-old[outside],-22,22)
    del rays
    torch.cuda.empty_cache()
    file=dest/"walk.glb"
    install(surface,file,raw,tex,allow)
    linked(surface,file)
    if not np.array_equal(pixels(*read_glb(file)),tex) or np.any(old[~allow]!=tex[~allow]):
        raise ValueError("Changed protected colours")
    stats=dict(observed=count,pixels=int(np.any(tex!=old,axis=2).sum()),limit=22)
    if interior:stats.update(wall_limit=62,assembly_only=int(np.sum(~same&np.any(tex!=old,axis=2))))
    return stats,old,tex,allow&same


def run(row,unit,fit,output,interior=False):
    name=row[0]
    start=time.monotonic()
    def log(*a):print(name,round(time.monotonic()-start,1),*a,flush=True)
    src=output_folder(row[1],name)
    dest=output_folder(output,name)
    proof=read(fit/"fit.json")
    record=read(src/"result.json")
    if (proof["source"]!=row[-1] or proof["origin"]!=row[1] or record["files"]["assembly.glb"]!=row[-1]
            or any(sha(src/f)!=v for f,v in record["files"].items())
            or any(sha(fit/f)!=v for f,v in proof["files"].items())):
        raise ValueError("Check source")
    seq=PixelCentre(unit)
    scale=seq.orbit.meters_per_pixel
    mesh=load_surface(output_folder(proof["rig"],name),scale)
    with np.load(fit/"correction.npz") as p,np.load(src/"correction.npz") as a:
        if not all(np.array_equal(a[k],p[k]) for k in ("scale","base","weights")):
            raise ValueError("Check control geometry")
        before,after,points=a["shape"],p["shape"],p["points"]
    with np.load(src/"standing.npz") as p:roles=p["roles"]
    with np.load(fit/"pitch.npz") as p:angle,pivot=p["angle"],p["pivot"]
    dest.mkdir(parents=True,exist_ok=False)
    for f in ("correction.npz","skin.npz","pitch.npz"):shutil.copyfile(fit/f,dest/f)
    shutil.copyfile(src/"axle.json",dest/"axle.json")
    update_shapes(src/"walk.glb",dest/"transition.glb",mesh,scale,before,after)
    linked(src/"walk.glb",dest/"transition.glb")
    limb=bool(proof.get("joints"))
    if limb:
        from refine_fit import Skin
        from refine_hoof_glb import retarget,LIMB
        if (tuple(proof["joints"])!=LIMB or name!="chariot_archer"
                or sha(src/"pitch.npz")!=sha(fit/"pitch.npz")):
            raise ValueError("Only one verified leg may change on a pitched frame")
        transform=retarget(dest/"transition.glb",dest/"surface.glb",Skin.load(fit/"skin.npz"),scale)
    elif np.any(angle):
        transform=animate(dest/"transition.glb",dest/"surface.glb",angle,pivot,scale)
    else:
        shutil.copyfile(dest/"transition.glb",dest/"surface.glb")
        transform=0.
    replay=replay_error(dest/"surface.glb",mesh,scale,points)
    if replay>.008:raise ValueError("Wrong imported poses")
    log("verified trajectory",replay)
    texture,old,new,mask=repaint(seq,src,dest,mesh,roles,bool(proof.get("tuning")),interior)
    log("colour",texture)
    validate_export(dest,"walk")
    times=proof["verify"]
    extra=inspect(dest,unit.ms,times)
    if [t for t,n in extra]!=times or any(n for t,n in extra):
        raise ValueError("Unresolved contact at imported frame")
    save(dest/"additional.json",dict(samples=extra))
    log("replayed suspect positions",len(extra))
    assembly(src,dest,src,old,new,mask,unit,frame=dest/"walk.glb",limb=limb)
    if interior:
        clean=pixels(*read_glb(src/"cart.glb"))
        empty=pixels(*read_glb(dest/"cart.glb"))
        if not np.array_equal(empty[~mask],clean[~mask]) or not np.array_equal(empty[mask],new[mask]):
            raise ValueError("Check empty cart lining")
    check_clock(dest/"assembly.glb",45,unit)
    log("seating confirmed")
    dense_import(dest,seq,unit)
    geo=read(dest/"geometry.json")
    if (len(geo["crossing_pairs"])!=16*seq.period or max(geo["crossing_pairs"])
            or geo["topology"]["rest_crossing_pairs"] or geo["loop_error_m"]>1.e-5
            or geo["bones"]!=int(row[2]) or geo["corrective"]["position_error_px"]>.008):
        raise ValueError("Invalid Blender motion")
    if (geo["rolling"]["rigid_error_px"]>.001 or any(geo["rolling"]["max_pairs"]) or
            geo["rolling"]["axis_dot"]<.9999):raise ValueError("Check wheel rigidity")
    log("Blender",len(geo["crossing_pairs"]))
    lib=native(ROOT)
    data=playback(dest/"walk.glb")
    result=np.array([[metrics(a,b) for a,b in pairs(lib,seq,data,30,d)] for d in range(32)])
    initial=np.asarray(read(src/"scores.json")["values"])[:,:,1]
    values=np.stack([initial,result],2)
    stats=evaluate(values)
    save(dest/"scores.json",dict(values=values.tolist()))
    info=dict(name=name,source=row[-1],rig=proof["rig"],parent=row[1],fit=sha(fit/"fit.json"),
              summary=stats,texture=texture,replay=replay,rotation=transform,seconds=time.monotonic()-start,
              files={p.name:sha(p) for p in dest.iterdir() if p.is_file()})
    if limb:info.update(joints=proof["joints"],patch=proof["patch"])
    save(dest/"result.json",info)
    log("replayed",stats)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for k in ("batch","fit","output"):parser.add_argument(k)
    parser.add_argument("names",nargs="+")
    parser.add_argument("--interior",action="store_true",help="Refit visible paint independently of empty cart lining")
    args=parser.parse_args()
    light()
    rows={r[0]:r for r in entries(args.batch)[1]}
    units=discover(ASSETS)
    for name in args.names:run(rows[name],units[name],output_folder(args.fit,name),args.output,args.interior)