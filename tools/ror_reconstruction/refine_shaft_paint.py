"""Reproject visible timber and exposed surfaces while retaining the independent cabin lining."""
import argparse
import shutil
import numpy as np
import torch
import trimesh

from night_worker import save,sha
from refine_action_bundle import checked
from refine_cart_publish import pixels,install
from refine_cart_views import Kernels,light,gpu
from refine_coach_archer import rail,terminal,opening
import refine_coach_bent as bent
from refine_waist_glb import extend
from refine_coach_uv import chart
from refine_color import refine,samples
from refine_deform import replay_error
from refine_fit import Skin
from refine_phase_colour import estimate,balance
from refine_silhouette_export import linked,validate_export,colour_mask
from refine_silhouette_fit import read
from refine_source import ASSETS,PixelCentre,discover,output_folder
from refine_tail_glb import encode
from refine_waist_sources import UNITS
from refine_waist_track import mesh_data
from rig_gltf import read_glb,read_mesh,accessor


def layout(src,fit,dest,info):
    pack,roles,tri,weld=mesh_data(src)
    n=len(pack["base"])
    with np.load(fit/"surface.npz") as p:mesh=trimesh.Trimesh(p["v"],p["f"],process=False)
    with np.load(fit/"correction.npz") as data:
        if not np.array_equal(data["base"],mesh.vertices):raise ValueError("Check surface")
        shape=data["shape"]
        points=data["points"]
        scale=float(data["scale"])
    v=mesh.vertices[:n]
    archer=src.name==UNITS[0]
    if archer:
        p=opening(v,tri,roles,info.get("profile","wide" if info.get("through") else "old"))
        parts=[rail(i,info["width"]) for i in (-1,1)]
        if info.get("ends"):parts.extend(terminal(i) for i in (-1,1))
        if not np.array_equal(mesh.faces[:len(p.f)],p.f):raise ValueError("Aperture triangle order")
    else:
        p=None
        parts=bent.parts(info["width"])
    _,_,faces,uv,tex=read_mesh(src/"walk.glb")
    split,obj,u,rect=chart(mesh,p,parts,v,tri,faces,weld,uv,len(tex))
    sk=Skin.load(fit/"skin.npz")
    tag=np.load(fit/"parts.npz")["tag"]
    file=dest/"surface.glb"
    old,raw=read_glb(src/"walk.glb")
    attrs=old["meshes"][0]["primitives"][0]["attributes"]
    material=None
    if "TEXCOORD_1" in attrs:
        old_uv=accessor(old,raw,attrs["TEXCOORD_1"])
        neutral=np.unique(old_uv[roles[weld]=="Body"],axis=0)
        if len(neutral)!=1:raise ValueError("Unexpected wall material")
        material=np.repeat(neutral,len(split),axis=0)
        kept=old_uv[faces[p.keep] if p is not None else faces]
        order=obj[:len(kept)]
        material[order]=kept
        if not np.array_equal(material[order],kept) or not np.all(material[obj[len(kept):]]==neutral):
            raise ValueError("Changed wheel or frame material")
    original=src/"walk.glb"
    if not archer:
        extend(original,dest/"skeleton.glb",sk,scale,weld,np.isin(tag,["Shaft","Hitch"]),count=1)
        original=dest/"skeleton.glb"
    encode(original,file,mesh,sk,shape,split,obj,u,scale,material=material)
    replay=replay_error(file,mesh,scale,points)
    if replay>.001:raise ValueError("Changed rig")
    print("baked topology",len(mesh.vertices),len(mesh.faces),rect,replay,flush=True)
    with np.load(src/"standing.npz") as data:standing=dict(data)
    for key in ("inside","sole","floor","used"):
        old=standing[key]
        standing[key]=np.r_[old,np.full(len(tag)-n,-1 if key=="used" else False,old.dtype)]
    standing["roles"]=tag
    np.savez(dest/"standing.npz",**standing)
    stand=read(src/"standing.json")
    stand["hitch"]["target"]="Shafts"
    if "braces" in stand:stand["braces"]["target"]="Shafts"
    save(dest/"standing.json",stand)
    prior=np.load(src/"groups.npz")["group"]
    names=[r["name"] for r in read(src/"parts.json")["parts"]]
    nwall=n if p is None else len(p.v)
    groups=np.r_[prior,np.full(nwall-n,names.index("Painted box"),prior.dtype),
                 np.full(len(mesh.vertices)-nwall,len(names),prior.dtype)]
    np.savez(dest/"groups.npz",group=groups,weld=split)
    for key in ("skin.npz","surface.npz","correction.npz"):shutil.copyfile(fit/key,dest/key)
    for key in ("pitch.npz","axle.json"):
        if (src/key).exists():shutil.copyfile(src/key,dest/key)
    return rect,tag[split],replay


def dye(src,dest,seq,rect,tags):
    surface=dest/"surface.glb"
    xyz,_,faces,uv,old=read_mesh(surface)
    clean=pixels(*read_glb(src/"cart.glb"))
    if not np.array_equal(old,pixels(*read_glb(src/"assembly.glb"))):raise ValueError("Original atlas")
    x,y,w,h=rect
    area=np.zeros(old.shape[:2],bool)
    area[y-3:y+h+4,x-3:x+w+4]=True
    same=np.all(old==clean,axis=2)
    if not np.all(same[area]):raise ValueError("Rect overlaps lining")
    n=len(old)
    changed=np.isin(tags,["Shaft","Horse","Hitch","Brace","Body","Rail"])
    allow=colour_mask(n,uv,faces,changed)
    wall=colour_mask(n,uv,faces,tags=="Body")
    allow=(allow&(same|wall))|area
    # The lower side of the new beams is seldom visible. Extend the
    # observed warm wood into the padded area of the two separate charts.
    seed=old.copy()
    seed[area]=[84,52,25]
    for j in range(2):
        a,b=x+5,y+98+j*48
        u=np.arange(-4,41)
        tint=np.cos(u*np.pi/18.)
        seed[b-4:b+41,a-4:a+205]=np.rint([137,90,44]+tint[:,None,None]*[32,24,16])
    rays,raw,links=samples(seq,30,surface,rows=seq.period,cap=100000000,temporal=True)
    if not np.array_equal(raw,old):raise ValueError("Incorrect start")
    k=Kernels()
    before=estimate(k,rays,links,old)
    mark=gpu(area,torch.bool)
    pick=[]
    for block in rays.split(500000):
        i,j=(block[:,:2]*(n-1)).long().clamp(0,n-1).T
        r,g,b=block[:,2:5].T
        wood=(r>g+5.)&(g>b+4.)&(b<148.)
        pick.append(block[mark[j,i]&wood])
    small=torch.cat(pick)
    if len(small)<30000:raise ValueError("Check visibility of shafts")
    print("wood",len(small),"metric",before,flush=True)
    del pick
    # Fit the cropped patch alone so the UV neighbourhood cannot carry
    # colours from an earlier use of the atlas into the new geometry.
    size=max(w,h)+2
    chip=np.pad(seed[y:y+h+2,x:x+w+2],((0,size-h-2),(0,size-w-2),(0,0)),mode="edge")
    small[:,:2]=(small[:,:2]*(n-1)-gpu([x,y]))/(size-1)
    chip=refine(chip,small,passes=24,diffusion=.30,anchor=.4,robust_floor=3.)
    seed[y:y+h+1,x:x+w+1]=chip[:h+1,:w+1]
    result=balance(k,rays,links,seed,seed,allow,.18,60,85)
    shade=old.copy()
    shade[allow]=result[allow]
    shade[area]=np.rint(.64*seed[area]+.36*result[area])
    for j in range(2):
        a,b=x+5,y+98+j*48
        cols=slice(a-1,a+202)
        smooth=.5*shade[b,cols]+.5*shade[b+36,cols]
        shade[b-2:b+1,cols]=shade[b+36:b+39,cols]=np.rint(smooth)
    after=estimate(k,rays,links,shade)
    print("after",after,flush=True)
    clean[allow&same]=shade[allow&same]
    install(surface,dest/"walk.glb",old,shade,allow)
    linked(surface,dest/"walk.glb")
    validate_export(dest,"walk")
    np.save(dest/"empty.npy",clean)
    return dict(observed=len(rays),wood=len(small),before=before,after=after)


def build(src,fit,dest,unit):
    checked(src,"result.json")
    info=checked(fit,"fit.json")
    if info["source"]!=sha(src/"result.json"):raise ValueError("Wrong baseline")
    dest.mkdir(exist_ok=False,parents=True)
    rect,tags,replay=layout(src,fit,dest,info)
    details=dye(src,dest,PixelCentre(unit),rect,tags)
    save(dest/"paint.json",dict(source=info["source"],fit=sha(fit/"fit.json"),replay=replay,
        chart=rect,stats=details,files={p.name:sha(p) for p in dest.iterdir()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("src","fit","output"):parser.add_argument(arg)
    parser.add_argument("--unit",choices=UNITS[:2],default=UNITS[0])
    args=parser.parse_args()
    light()
    unit=discover(ASSETS)[args.unit]
    build(*(output_folder(path,unit.name) for path in (args.src,args.fit,args.output)),unit)