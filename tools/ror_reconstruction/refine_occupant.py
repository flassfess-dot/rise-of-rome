"""Separate the standing occupant from an already checked carriage and horse."""
import argparse
import json
import os
import time

import numpy as np
import torch

from night_hull import native
from night_worker import save,sha,throttle
from refine_color import refine,replace_atlas,samples
from refine_contours import Kernels
from refine_correct import control_metadata,schedule
from refine_deform import replay_error
from refine_dense import inspect,result
from refine_export import assess
from refine_fit import Skin
from refine_motion import result as motion_result
from refine_polish import load_surface
from refine_shape import previous
from refine_source import ASSETS,ROOT,PixelCentre,discover,output_folder
from refine_suite import verified
from refine_attachment import audit,frozen_plan
from refine_cabin import layout,anchor_local,round_hem,separate_contacts
from refine_guard_correct import guard
from refine_impact import sweep
from refine_cabin_color import paint_interior,separate_colours


def run(unit,parent,version,coach=False,fit=None,harness=None,trace=None,finish=None,local=None,stance=None,joinery=None,braces=None,posts=None,overhang=None,crest=None):
    if crest and not posts:raise ValueError("Check the seated corner posts first")
    if posts and not braces:raise ValueError("Check fitted stays first")
    if braces and not joinery:raise ValueError("Check fitted shafts and handrail first")
    if joinery and (unit.name!="chariot_archer" or not stance or not local):raise ValueError("Fit the archer first")
    crew=bool(stance and unit.name in ("chariot","scythed_chariot"))
    if overhang and not crew:raise ValueError("Fit the high-sided cart and its standing driver first")
    if crew and (not harness or trace):raise ValueError("Check high-sided chassis")
    if stance and not (crew or local):raise ValueError("Build the fitted compartment first")
    if local and not finish:raise ValueError("Build the raised shell first")
    if finish and not trace:raise ValueError("Build the complete standing archer before refining the body")
    if trace and not harness:raise ValueError("Build the checked hitch before adding fine details")
    if harness and not fit:raise ValueError("Fit the frame before installing the harness")
    start=time.monotonic()
    name=unit.name
    coach=coach or fit is not None or name!="chariot_archer"
    def tick(item):print(name,round(time.monotonic()-start,1),item,flush=True)
    src=output_folder(parent,name)
    dest=output_folder(version,name)
    if dest.exists():
        raise FileExistsError(dest)
    if not verified(src):raise ValueError("Check input checksums")
    def read(key):return json.loads((src/(key+".json")).read_bytes())
    rec,geometry,meta=read("report"),read("geometry"),read("corrective")
    root=ROOT/"experiments"
    digest=sha(src/"walk.glb")
    dense=result(root,digest,geometry["crossing_pairs"],geometry["topology"]["rest_crossing_pairs"])
    seq=PixelCentre(unit)
    prev,_=previous(unit)
    angle=rec["angle"]
    scale=seq.orbit.meters_per_pixel
    motion=motion_result(root,digest,seq.period)
    kinds=[k for k,key in (("axle","rolling"),("basket","carried"),("feature","feature")) if geometry.get(key)]
    if (angle!=30 or not dense or dense["substeps"]!=16 or dense["peak"] or dense["rest"]
            or not motion or motion["partial"] or motion["hits"]
            or "surface_patch" in meta or "stride" in meta or geometry.get("rowing")
            or ("retained" in meta and kinds!=["feature"])
            or kinds!=([meta["attachment"]["kind"]] if "attachment" in meta else [])
            or rec["registration"]!=json.loads(json.dumps(seq.manifest()))
            or rec["previous_hash"]!=sha(prev/"walk.glb")):
        raise ValueError("Requires a clean corrected surface with compatible tracks")
    mesh=load_surface(src,scale)
    skin=Skin.load(src/"skin.npz")
    with np.load(src/"correction.npz") as pack:
        sh=pack["shape"]
        weights=pack["weights"]
        old=pack["points"]
        if (not np.array_equal(mesh.vertices,pack["base"]) or float(pack["scale"])!=scale
                or not np.array_equal(weights,schedule(seq.period,len(sh)))
                or replay_error(src/"walk.glb",mesh,scale,old)>.008):
            raise ValueError("Parent animation mismatch")
    sizes={"chariot_archer":452,"chariot":452,"scythed_chariot":464}
    if name not in sizes or kinds!=["axle"] or seq.period!=45 or seq.orbit.canvas_size!=sizes[name]:
        raise ValueError("This partition needs the registered 45-phase cart")
    plan=frozen_plan(seq,src,mesh,skin,sh,old,meta["attachment"],digest)
    if bool(plan["info"]["horse_vertices"])!=(name=="scythed_chariot"):raise ValueError("Unexpected horse layout")
    if name=="chariot_archer" and "openings" not in meta:raise ValueError("Register the lower openings first")
    if coach:
        from refine_coach import prepare
        body,rig,delta,index,used,tags,floor,sole,j=prepare(mesh,skin,sh,name,tick)
        inside=tags=="Driver"
    else:
        body,rig,delta,index,used,inside,floor,sole,j=layout(mesh,skin,sh,tick,name)
    # A two-horse cart has zero offsets on the filled interior as well as on both wheels.
    # Only the obsolete filler within the documented cabin may be discarded.
    keep=np.isin(plan["locked"],used)
    removed=plan["locked"][~keep]
    if coach and plan["info"]["horse_vertices"]:
        plan["horse_groups"]=[np.flatnonzero(tags==t) for t in ("Horse.R","Horse.L")]
        for ids,count in zip(plan["horse_groups"],plan["info"]["horse_vertices"],strict=True):
            if (len(ids)!=count or np.any(used[ids]>=len(mesh.vertices)) or
                    not np.array_equal(body.vertices[ids],mesh.vertices[used[ids]])):
                raise ValueError("Missing or edited horse")
    if len(removed):
        x,y,z=mesh.vertices[removed].T
        if coach:
            if (np.intersect1d(removed,plan["rigid"]).size
                    or not np.all((np.abs(x)<74)&(y>-2.0)&(y<139)&(z>21)&(z<138))):
                raise ValueError(f"Outside the replaced body {mesh.vertices[removed].min(0)}, {mesh.vertices[removed].max(0)}")
        else:
            raise ValueError("Lost fixed points outside original filled interior")
        plan["positions"]=plan["positions"][:,keep]
        plan["vertices"]=plan["vertices"][keep]
        plan["locked"]=plan["locked"][keep]
        tick(("retired cabin filler",len(removed)))
    frozen=np.searchsorted(used,plan["locked"])
    k=Kernels()
    if coach:
        fixed_parts=np.isin(tags,["Deck","Frame","Rail","Body","Upright","Trim"])
        trial=delta
        locked=np.union1d(frozen,np.flatnonzero(fixed_parts|sole))
        if (np.any(rig.ids[fixed_parts,0]!=j) or np.any(rig.weights[fixed_parts,0]!=1.)
                or np.any(trial[:,fixed_parts])):raise ValueError("Chassis is not rigid")
    else:
        body=round_hem(body,inside)
        border,falloff=(135.,22.) if name=="chariot_archer" else (104.,36.)
        rig,trial,_=anchor_local(body,rig,delta,inside,floor,frozen,j,border,falloff)
        locked=np.union1d(frozen,np.flatnonzero(floor|sole))
    body,changes=separate_contacts(body,rig,k,locked,scale,tick)
    torch.cuda.empty_cache()
    adjusted,points,bounds=guard(body,rig,trial,tick,gradual=True,locked=locked)
    torch.cuda.empty_cache()
    if fit is not None:
        from refine_cart_fit import apply_fit
        body,points,calibration=apply_fit(output_folder(fit,name),body,rig,adjusted,points,tags,j,k,scale)
        tick(("cabinet",calibration))
    if harness:
        from refine_hitch import upgrade
        body,rig,points,tags,junction=upgrade(output_folder(harness,name),body,rig,adjusted,points,tags,k,scale)
        fixed_parts=np.isin(tags,["Deck","Frame","Rail","Body","Upright","Trim"])
        tick(("hitch",junction))
    if crew:
        from refine_stance import apply as apply_stance
        reference_body=body
        body,points,posture=apply_stance(output_folder(stance,name),body,rig,adjusted,points,tags,sole,j,scale)
        if overhang:
            from refine_overhang import apply as apply_overhang
            reference_body=body
            body,points,platform=apply_overhang(output_folder(overhang,name),body,rig,adjusted,points,tags,sole)
            tick(("platform",platform))
        checked,poses,bounds=guard(body,rig,adjusted,tick,gradual=True)
        if not np.array_equal(checked,adjusted) or np.max(abs(poses-points))>.001:
            raise ValueError("Unexpected change to the inherited animation")
        tick(("posture",posture))
    if trace:
        from refine_trace_mesh import attach
        reference_body=body
        torch.cuda.empty_cache()
        body,rig,adjusted,points,keep,stroke,bounds=attach(
            output_folder(trace,name),body,rig,adjusted,points,tags,k,scale,tick)
        n=stroke["vertices"]
        tags=np.r_[tags,np.full(n,"Driver")]
        inside=tags=="Driver"
        sole,floor=np.pad(sole,(0,n)),np.pad(floor,(0,n))
        used=np.r_[used,np.arange(n)+max(used[-1]+1,len(mesh.vertices))]
        index=index[keep[:len(index)]]
        tick(("trace",stroke))
    if finish:
        from refine_panels import apply
        before=body
        torch.cuda.empty_cache()
        body,rig,adjusted,points,tags,coachwork=apply(
            output_folder(finish,name),before,rig,adjusted,points,tags,k,scale)
        if local:
            from refine_cart_local import verify_local
            folder=output_folder(local,name)
            verify_local(folder,body,points,tags)
            body,points,coachwork["local"]=apply_fit(folder,body,rig,adjusted,points,tags,j,k,scale)
        n=coachwork["vertices"]
        inside,sole,floor=(np.pad(a,(0,n)) for a in (inside,sole,floor))
        used=np.r_[used,np.arange(n)+used[-1]+1]
        fixed_parts=np.isin(tags,["Deck","Frame","Rail","Body","Upright","Trim"])
        if stance:
            from refine_stance import apply as apply_stance
            body,points,coachwork["stance"]=apply_stance(
                output_folder(stance,name),body,rig,adjusted,points,tags,sole,j,scale)
        if joinery:
            from refine_joinery import apply as apply_joinery
            reference_cart=body
            body,points,coachwork["joinery"]=apply_joinery(
                output_folder(joinery,name),body,rig,adjusted,points,tags)
        if braces:
            from refine_stays import apply as apply_stays
            reference_cart=body
            body,rig,adjusted,points,tags,stays=apply_stays(
                output_folder(braces,name),body,rig,adjusted,points,tags)
            n=stays["vertices"]
            inside,sole,floor,fixed_parts=(np.pad(a,(0,n)) for a in (inside,sole,floor,fixed_parts))
            used=np.r_[used,np.arange(n)+used[-1]+1]
        if posts:
            from refine_posts import apply as apply_posts
            reference_cart=body
            body,points,post_info=apply_posts(output_folder(posts,name),body,rig,adjusted,points,tags)
        if crest:
            from refine_crest import apply as apply_crest
            reference_cart=body
            body,points,upper=apply_crest(output_folder(crest,name),body,rig,adjusted,points,tags)
        checked,poses,bounds=guard(body,rig,adjusted,tick,gradual=True)
        if not np.array_equal(checked,adjusted) or np.max(abs(poses-points))>.001:
            raise ValueError("Chassis changed the original animation")
        tick(("shell",coachwork))
    hits=sweep(k,body,rig,adjusted,128)
    tick(("full sweep",len(hits)))
    if len(hits):raise ValueError("Intersections at high sampling rate")
    info=dict(removed_fixed=len(removed),changes=changes,driver=int(inside.sum()),driver_faces=int(inside[body.faces].all(1).sum()),
              station=int(j),sole=int(sole.sum()),floor=int(floor.sum()),gap_px=.18,components=body.body_count,
              original_vertices=len(mesh.vertices),original_faces=len(mesh.faces),preserved=len(index),
              vertices=len(body.vertices),faces=len(body.faces),samples=5760,contacts=0)
    if np.ptp(inside[body.faces].astype(int),axis=1).any():raise ValueError("Bridge across parts")
    if np.any(adjusted[:,sole|floor]):raise ValueError("Moving floor")
    if not np.array_equal(used[frozen],plan["locked"]):raise ValueError("Different fixed points")
    plan.update(locked=frozen,rigid=np.searchsorted(used,plan["rigid"]))
    dest.mkdir(parents=True)
    if coach:
        info["roles"]={key:int((tags==key).sum()) for key in np.unique(tags)}
        info["rigid_structure"]=int(fixed_parts.sum())
    if fit is not None:info["fit"]=calibration
    if harness:info["hitch"]=junction
    if crew:info["stance"]=posture
    if overhang:info["overhang"]=platform
    if trace:info["trace"]=stroke
    if finish:info["finish"]=coachwork
    if braces:info["braces"]=stays
    if posts:info["posts"]=post_info
    if crest:info["crest"]=upper
    save(dest/"standing.json",info)
    save(dest/"bounds.json",bounds)
    np.savez(dest/"standing.npz",index=index,used=used,inside=inside,sole=sole,floor=floor,removed_fixed=removed,**(dict(roles=tags) if coach else {}))
    np.savez(dest/"surface.npz",v=body.vertices,f=body.faces)
    rig.save(dest/"skin.npz")
    np.savez(dest/"correction.npz",points=points,base=body.vertices,scale=scale,weights=weights,shape=adjusted)

    from refine_opening_uv import write
    torch.cuda.empty_cache()
    base=dest/"unpainted.glb"
    if posts:
        from refine_joinery import export
        tex,tile,settings,mapping=export(output_folder(crest or posts,name),base,reference_cart,
                                         body,rig,adjusted,tags,scale)
    elif braces:
        from refine_stays import export
        tex,tile,settings,mapping=export(output_folder(braces,name),seq,base,reference_cart,
                                         body,rig,adjusted,tags,scale)
        tick(("front stays",tile["braces"]))
    elif joinery:
        from refine_joinery import export
        tex,tile,settings,mapping=export(output_folder(joinery,name),base,reference_cart,
                                         body,rig,adjusted,tags,scale)
    elif finish:
        from refine_coach_paint import finish_atlas
        tex,tile,settings,mapping=finish_atlas(output_folder(finish,name),seq,base,before,
                                                body,rig,adjusted,tags,scale,
                                                output_folder(stance,name) if stance else None,sole)
        tick(("registered finish",tile["finish"]))
    elif overhang:
        from refine_overhang import export
        tex,tile,settings=export(output_folder(overhang,name),base,reference_body,body,rig,adjusted,scale)
    elif crew:
        from refine_crew import export_crew
        tex,tile,settings=export_crew(output_folder(stance,name),seq,base,reference_body,
                                      body,rig,adjusted,tags,scale,sole)
        tick(("footwear",tile["stance"]))
    elif trace:
        from refine_trace_mesh import export
        tex,tile,settings=export(output_folder(stroke["version"],name),stroke,base,reference_body,
                                 body,rig,adjusted,keep,scale)
    else:
        original=write(src/"walk.glb",base,mesh,body,rig,adjusted,used,index,scale,extent=768 if coach else 512)
        if coach:
            from refine_frame import append_support
            append_support(base,rig,j,scale)
        rays,raw=samples(seq,angle,base,rows=seq.period,cap=seq.period*32*seq.orbit.canvas_size**2)
        settings=dict(passes=100,diffusion=.04,anchor=.002,robust_floor=1.6)
        raw,covered=paint_interior(raw,base,body,inside,scale,original)
        tex=refine(raw,rays,**settings)
        wall=(rays[:,0]>=original/(len(tex)-1))&(rays[:,1]>=original/(len(tex)-1))
        tile=dict(rays=int(wall.sum()),side=len(tex)-original,covered=covered)
        tick(("visible",tile))
        settings.update(all_visible=True,rays=len(rays))
        observation=None
        if fit is not None:
            from refine_wood_color import support_map
            evidence=support_map(rays,len(tex),original)
            observation=tex,evidence
            tile["measured_texels"]=int((evidence>=1.).sum())
        del rays
        torch.cuda.empty_cache()
        tex,tile["interior"]=separate_colours(tex,base,body,inside,scale,original,name)
        if coach:
            from refine_wood_color import wood_texture
            tex,tile["wood"]=wood_texture(tex,base,body,tags,scale,original,name,observation)
        tick(("interior",tile["interior"]))
    error=replay_error(base,body,scale,points)
    if not error<=.008:raise ValueError("Incorrect animation after export")
    tick(("replayed",error))
    if finish:
        from refine_coach_paint import save_finish
        save_finish(base,dest/"walk.glb",tex,mapping)
    else:
        replace_atlas(base,dest/"walk.glb",tex)
    item=audit(seq,src,prev,dest,body,rig,plan,adjusted)
    tick(("fixed",item["errors_px"]))
    ref=dict(version=parent,hash=digest)
    save(dest/"parent.json",ref)
    info.update(source=digest,output=sha(dest/"walk.glb"),fixed=len(frozen),tile=tile,
                views=32,period=seq.period,remap=sha(dest/"standing.npz"))
    save(dest/"corrective.json",dict(parent=ref,guard=bounds,standing=info,attachment=item,
         replay_px=error,texture=settings,mean_px=float(np.linalg.norm(adjusted,axis=-1).mean()),
         **control_metadata(meta)))
    assess(unit,seq,native(ROOT),angle,rec["bind"],rig,prev,dest,tick,4,True)
    inspect(version+"/"+name,unit,16)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("case")
    parser.add_argument("--version",required=True)
    parser.add_argument("--coach",action="store_true",help="Reconstruct frame and open painted compartment separately")
    parser.add_argument("--fit",help="Apply a checked multi-view fit to the rigid body")
    parser.add_argument("--harness",help="Rebuild the hitch on this verified fitted cart")
    parser.add_argument("--trace",help="Measured narrow detail on the checked figure")
    parser.add_argument("--finish",help="Checked standing figure with unchanged animation and hitch")
    parser.add_argument("--local",help="Refine the complete shell with the frame-wise objective")
    parser.add_argument("--stance",help="Reference with a verified shell and a stationary lower body")
    parser.add_argument("--joinery",help="Reprofile shafts, braces, timbers and trim on a checked standing cart")
    parser.add_argument("--braces",help="Fit both articulated front stays to the checked joinery")
    parser.add_argument("--posts",help="Taper both pairs of supports and seat the fittings on a checked cart")
    parser.add_argument("--crest",help="Refit the painted box upper edge and eight fittings together")
    parser.add_argument("--overhang",help="Refit rear timbers and deck after verifying the standing pose")
    args=parser.parse_args()
    version,name=args.case.split("/")
    device=os.environ.get("CUDA_VISIBLE_DEVICES")
    throttle(2)
    if device is None:os.environ.pop("CUDA_VISIBLE_DEVICES",None)
    else:os.environ["CUDA_VISIBLE_DEVICES"]=device
    torch.set_num_threads(1)
    run(discover(ASSETS)[name],version,args.version,args.coach,args.fit,args.harness,args.trace,args.finish,args.local,args.stance,args.joinery,args.braces,args.posts,args.overhang,args.crest)