"""Publish and independently replay a re-topologised horse, retaining the cart and driver split."""
import argparse
import shutil
import time

import numpy as np
import torch

from night_hull import native
from night_review import playback,pairs
from night_worker import sha,save
from refine_assembly import reindex
from refine_cart_publish import install,pixels
from refine_cart_views import light
from refine_color import refine,samples
from refine_deform import replay_error
from refine_detach import publish
from refine_export import metrics
from refine_fit import Skin
from refine_motion import inspect
from refine_polish import load_surface
from refine_silhouette_export import linked,validate_export,colour_mask,dense_import,run_blender
from refine_silhouette_fit import read
from refine_silhouette_publish import check_clock,evaluate
from refine_source import ASSETS,ROOT,discover,PixelCentre,output_folder
from refine_tail_fit import N,S
from refine_tail_glb import remap,vacant,encode
from refine_tail_ring import trim,stitch
from rig_gltf import read_glb,save_glb,read_mesh


def layout(src,dest,brush,mesh,skin,shape,scale):
    with np.load(brush/"brush.npz") as arrays:
        f=arrays["source"]
        g=arrays["patch"]
        old=arrays["old"]
    with np.load(src/"standing.npz") as data:standing=dict(data)
    with np.load(src/"groups.npz") as data:weld,labels=data["weld"],data["group"]
    role=standing["roles"]
    ring=trim(np.load(src/"correction.npz")["base"],f,role,24.53)
    if not np.array_equal(old,ring.old) or not np.array_equal(stitch(ring.fraction,N,len(S)),g):
        raise ValueError("Check seam")
    more=len(mesh.vertices)-len(old)
    _,_,tri,uv,image=read_mesh(src/"walk.glb")
    rect=(*vacant(uv,tri,len(image),128,112),128,112)
    split,out,st=remap(f,ring,tri,uv,weld,g,N,len(S),rect,len(image))
    if not np.array_equal(split[out],mesh.faces):raise ValueError("Different triangle order")
    encode(src/"walk.glb",dest/"surface.glb",mesh,skin,shape,split,out,st,scale)
    group,=np.unique(labels[role=="Horse"])
    label=np.r_[labels[old],np.full(more,group,labels.dtype)]
    np.savez(dest/"groups.npz",group=label,weld=split)
    # Keep the original indices of retained vertices. The sewn patch is new.
    current={}
    for key in ("inside","sole","floor","used","roles"):
        prior=standing[key]
        value={"used":-1,"roles":"Horse"}.get(key,False)
        current[key]=np.r_[prior[old],np.full(more,value,dtype=prior.dtype)]
    index=standing["index"][ring.keep[f[:len(standing["index"])]].all(1)]
    np.savez(dest/"standing.npz",index=index,removed_fixed=standing["removed_fixed"],**current)
    info=read(src/"standing.json")
    hinge=info["hitch"]
    caps=np.array(hinge["caps"])
    if not np.all(ring.keep[caps]):raise ValueError("Missing sockets")
    hinge["caps"]=np.searchsorted(old,caps).tolist()
    report=dict(hitch=hinge,overhang=info["overhang"],retained=len(old),new=more,rect=rect)
    save(dest/"standing.json",report)
    return rect,current["roles"],label,split,out


def paint(src,dest,seq,rect,tags,split,proof):
    surface=dest/"surface.glb"
    xyz,_,faces,uv,old=read_mesh(surface)
    if not np.array_equal(old,pixels(*read_glb(src/"assembly.glb"))):raise ValueError("Check old texture")
    clean=pixels(*read_glb(src/"cart.glb"))
    allow=colour_mask(len(old),uv,faces,np.isin(tags[split],["Horse","Hitch","Driver"]))
    same=(old==clean).all(2)
    x,y,width,height=rect
    lock=np.zeros_like(allow)
    lock[y-4:y+height+5,x-4:x+width+5]=True
    if not same[lock].all():raise ValueError("Overlaps the empty cabin texture")
    allow=(allow|lock)&same
    tack=colour_mask(len(old),uv,faces,tags[split]=="Hitch")
    # Use the measured dark / middle / light tones as a low-frequency prior
    # for locks hidden by the leg or the box. Never transfer an entire pose.
    palette=np.mean([p["colours"] for p in proof["additional"].values()],axis=0)
    seed=old.copy()
    yy,xx=np.nonzero(lock)
    theta=(xx-x)*(2*np.pi/width)
    strand=np.cos(5*theta+.22*np.sin((yy-y)*.047))+.25*np.sin(9*theta)
    intensity=np.clip(.22*strand-.32*np.cos(theta),-.8,.8)
    seed[lock]=np.rint(palette[1]+abs(intensity[:,None])*(np.where((intensity>0)[:,None],palette[2],palette[0])-palette[1]))
    rays,raw=samples(seq,30,surface,rows=seq.period,cap=seq.period*32*seq.orbit.canvas_size**2)
    if not np.array_equal(raw,old):raise ValueError("Atlas mismatch")
    accepted=[]
    mask=torch.as_tensor(allow,device=rays.device)
    hair=0
    for block in rays.split(500000):
        i,j=(block[:,:2]*(len(seed)-1)).long().clamp(0,len(seed)-2).T
        selected=mask[j,i]|mask[j+1,i]|mask[j,i+1]|mask[j+1,i+1]
        brush=(i>=x-2)&(i<=x+width+2)&(j>=y-2)&(j<=y+height+2)
        r,g,b=block[:,2:5].T
        # Reject the gold shaft and saturated blue or skin-coloured occluders.
        valid=(r>=g-3)&(b<=g+6)&(g<=88)&(r<=129)&(b<=72)
        selected&=~brush|valid
        hair+=int((brush&selected).sum())
        accepted.append(block[selected])
    rays=torch.cat(accepted)
    del accepted
    if hair<30000:raise ValueError("No direct observations of the new UV chart")
    updated=refine(seed,rays,passes=76,diffusion=.04,anchor=.006,robust_floor=1.3)
    del rays
    torch.cuda.empty_cache()
    tex=old.copy()
    tex[allow]=old[allow]+np.clip(updated[allow].astype(int)-old[allow],-22,22)
    tex[allow&tack]=updated[allow&tack]
    tex[lock]=updated[lock]
    # Bleed into the unused gutter at both sides of the wrap.
    row=slice(y,y+height+1)
    a=tex[row,x].astype(float)
    b=tex[row,x+width].astype(float)
    tex[row,x-3:x+1]=tex[row,x+width:x+width+4]=np.rint((a+b)*.5)[:,None]
    file=dest/"walk.glb"
    install(surface,file,old,tex,allow)
    linked(surface,file)
    if np.any(old[~allow]!=tex[~allow]):raise ValueError("Changed protected texture")
    clean[allow]=tex[allow]
    return tex,clean,dict(chart=rect,observations=hair,colours=palette.tolist(),
                          pixels=int(np.any(tex!=old,axis=2).sum()))


def assembly(src,dest,unit,tex,clean,group,split,tri,extra=()):
    scene,raw=read_glb(dest/"walk.glb")
    names=[p["name"] for p in read(src/"parts.json")["parts"]]+list(extra)
    labels=group[split]
    binary,_=reindex(scene,raw,labels,names)
    out=dest/"assembly.glb"
    save_glb(scene,binary,out)
    validate_export(dest,"assembly")
    if not np.array_equal(pixels(scene,binary),tex):raise ValueError("Different colour in assembly")
    parts=[dict(name=title,vertices=int((labels==j).sum()),faces=int((labels[tri[:,0]]==j).sum()))
           for j,title in enumerate(names)]
    save(dest/"parts.json",dict(parts=parts,source=sha(dest/"walk.glb"),output=sha(out)))
    run_blender("refine_assembly_blender.py",dest,dest,unit.ms)
    evidence=read(dest/"assembly.json")
    if (evidence["minimum"]<=40. or evidence["sole"]!=40 or evidence["max_error"]>=.008
            or len(evidence["values"])!=46):raise ValueError("Check driver support")
    objects={stem:publish(dest,stem,scene,binary,palette) for stem,palette in (("driver",tex),("cart",clean))}
    save(dest/"split.json",dict(objects=objects,source=sha(out)))
    run_blender("refine_detach_blender.py",dest,dest,unit.ms)
    check_clock(out,45,unit)


def export(src,brush,fit,dest,seq):
    begin=time.monotonic()
    def log(*a):print(src.name,round(time.monotonic()-begin,1),*a,flush=True)
    rec=read(src/"result.json")
    proof=read(brush/"fit.json")
    decision=read(fit/"fit.json")
    if (proof["source"]!=sha(src/"result.json") or decision["brush"]!=sha(brush/"fit.json")
            or proof["walk"]!=sha(seq.unit.sheet) or decision["samples"]!=5760 or proof["samples"]!=5760):
        raise ValueError("Check assembly inputs")
    for folder,item in ((src,rec),(brush,proof),(fit,decision)):
        if any(sha(folder/f)!=h for f,h in item["files"].items()):raise ValueError("Changed source "+str(folder))
    for action in proof["additional"].values():
        if sha(seq.unit.sheet.parent/action["source"])!=action["sha256"]:raise ValueError("Changed observation")
    unit=seq.unit
    dest.mkdir(exist_ok=False,parents=True)
    for folder,files in ((src,["axle.json"]),(brush,["surface.npz","skin.npz"]),(fit,["correction.npz"])):
        for f in files:shutil.copyfile(folder/f,dest/f)
    skin=Skin.load(dest/"skin.npz")
    scale=seq.orbit.meters_per_pixel
    mesh=load_surface(dest,scale)
    with np.load(dest/"correction.npz") as pack:
        if not np.array_equal(pack["base"],mesh.vertices):raise ValueError("Incorrect bind vertices")
        q=pack["shape"]
        points=pack["points"]
    rect,tags,group,split,tri=layout(src,dest,brush,mesh,skin,q,scale)
    surface=dest/"surface.glb"
    replay=replay_error(surface,mesh,scale,points)
    if replay>.008:raise ValueError("Check animated replacement")
    log("surface",replay)
    tex,clean,details=paint(src,dest,seq,rect,tags,split,proof)
    validate_export(dest,"walk")
    log("texture",details)
    # Include the single additional near-coplanar report at t=734/32.
    times=sorted(set(decision["verify"]+proof["verify"]+[2936]))
    extra=inspect(dest,unit.ms,times)
    if [t for t,n in extra]!=times or any(n for t,n in extra):raise ValueError("Check additional samples")
    save(dest/"additional.json",dict(samples=extra))
    assembly(src,dest,unit,tex,clean,group,split,tri)
    log("assembly",len(extra),"extra poses checked")
    dense_import(dest,seq,unit)
    geo=read(dest/"geometry.json")
    if (len(geo["crossing_pairs"])!=16*seq.period or max(geo["crossing_pairs"])
            or geo["topology"]["rest_crossing_pairs"] or geo["loop_error_m"]>1.e-5
            or geo["bones"]!=len(skin.names) or geo["corrective"]["position_error_px"]>.008
            or geo["rolling"]["rigid_error_px"]>.001 or any(geo["rolling"]["max_pairs"])
            or geo["rolling"]["axis_dot"]<.9999):
        raise ValueError("Check Blender import")
    log("Blender",len(geo["crossing_pairs"]))
    lib=native(ROOT)
    data=playback(dest/"walk.glb")
    result=np.array([[metrics(a,b) for a,b in pairs(lib,seq,data,30,d)] for d in range(32)])
    initial=np.asarray(read(src/"scores.json")["values"])[:,:,1]
    values=np.stack([initial,result],2)
    stats=evaluate(values)
    save(dest/"scores.json",dict(values=values.tolist()))
    info=dict(name=src.name,source=rec["files"]["assembly.glb"],rig=dest.parent.name,parent=src.parent.name,
              brush=sha(brush/"fit.json"),fit=sha(fit/"fit.json"),summary=stats,texture=details,
              replay=replay,seconds=time.monotonic()-begin,files={p.name:sha(p) for p in dest.iterdir() if p.is_file()})
    save(dest/"result.json",info)
    log("replayed",stats)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("parent","brush","fit","output"):parser.add_argument(key)
    args=parser.parse_args()
    light()
    unit=discover(ASSETS)["chariot"]
    export(*(output_folder(x,unit.name) for x in (args.parent,args.brush,args.fit,args.output)),PixelCentre(unit))