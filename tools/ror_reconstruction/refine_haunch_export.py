"""Preserve registered skeletons and the occupied cabin, replace only the standalone horse."""
import argparse
from dataclasses import replace
from shutil import copyfile
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from night_worker import save,sha,throttle
from refine_action_bundle import checked
from refine_actor_glb import ACTORS,atlas,combine
from refine_actor_stage import Stage
from refine_correct_glb import append_array
from refine_fit import Skin
from refine_haunch import donor_data
from refine_silhouette_export import run_blender,validate_export
from refine_silhouette_fit import read
from refine_source import output_folder
from refine_tail_glb import encode,put,vacant
from refine_actor_cloth import mapped
from rig_gltf import read_glb,save_glb,accessor


def textile(xyz):
    x,y,z=xyz.T
    t=np.clip((z-76.)/48.,0.,1.)
    # Broad shadow under the pole, lighter weave across the spine.
    shade=t*t*(3.-2.*t)
    return np.array([10.,8.,62.])+np.array([24.,28.,158.])*shade[:,None]


def cover(xyz,tri,uv,image):
    # Re-cover any trace of the rider at the cut. Stamp the hem once
    # in the first pose so it follows skinning, never the active camera.
    pix,loc,d=mapped(xyz[tri.ravel()],np.arange(tri.size,dtype=np.int32).reshape(-1,3),
                      np.ascontiguousarray(uv.reshape(-1,2),np.float32),len(image))
    x,y,z=loc.T
    result=image.copy()
    src=image[pix].astype(float)
    r,g,b=src.T
    border=y+56.5+.112*(z-96.)+.54*np.maximum(85.-z,0.)
    active=(border<9.)&(z>60.)
    cloth=textile(loc)
    side=(x<0.)[:,None]
    cloth*=(1.-.065*side)
    cloth+=1.2*np.sin(z[:,None]*3.74+y[:,None]*5.18)
    coat=(z>60.)&(border>=5.)&(border<16.)&(d==0)&(b<=r+12.)
    if np.count_nonzero(coat)<30:raise ValueError("Missing flank")
    basis=np.column_stack([x*.78,z,22.*np.sign(x)])
    chosen=np.flatnonzero(active)
    a=cKDTree(basis[coat]).query(basis[chosen],k=11)[1]
    fur=np.median(src[coat][a],axis=1)
    w=np.clip((border[chosen]-1.)/8.,0.,1.)[:,None]
    fur+=w*(src[chosen]-fur)
    weight=np.clip((border[chosen]+.6)/1.2,0.,1.)[:,None]
    hem=1.-.29*np.exp(-((border[chosen]+.65)/.88)**2)
    src[chosen]=((1.-weight)*cloth[chosen]+weight*fur)*hem[:,None]
    result[pix]=np.clip(np.rint(src),0,255).astype(np.uint8)
    return result


def front_cloth(points,f,uv,image):
    pix,loc,_=mapped(points,np.ascontiguousarray(f,np.int32),np.ascontiguousarray(uv,np.float32),len(image))
    x,y,z=loc.T
    result=image.copy()
    src=image[pix].astype(float)
    fade=np.clip((y+89.)/11.,0.,1.)*np.clip((z-57.)/7.,0.,1.)
    result[pix]=np.clip(np.rint(src+(textile(loc)-src)*fade[:,None]),0,255).astype(np.uint8)
    return result


def texture(assembly,old,donor,tex):
    a=assembly
    ids,old_tri,old_uv=old
    cell_ids=np.searchsorted(np.flatnonzero(tex["mask"]),a["ai"][tex["mask"][a["ai"]]])
    f=old_tri[cell_ids]
    keep=tex["mask"][a["ai"]]
    x,y=vacant(old_uv,f,len(tex["image"]),1024,1110)
    ix,remap=np.unique(f,return_inverse=True)
    corners=np.searchsorted(a["a"],ids[ix])
    result=front_cloth(a["q"][0,corners],remap.reshape(-1,3),old_uv[ix],tex["image"])
    shifted=a["f"][len(keep):len(keep)+len(a["bi"])]-len(a["a"])
    sampled=donor["uv"][a["bi"]]
    image=cover(a["q"][0,len(a["a"]):],shifted,sampled,donor["tex"])
    result[y:y+1024,x:x+1024]=image
    rear=sampled*1023.+[x,y]
    local=a["uv"]*[976.,56.]+[x+20,y+1038]
    chart=a["uv"].reshape(-1,2)
    positions=a["q"][0,a["f"][len(keep)+len(a["bi"]):].ravel()]
    ends=[]
    for edge in (0.,1.):
        use=chart[:,1]==edge
        u,index=np.unique(chart[use,0],return_index=True)
        p=positions[use][index]
        line=np.column_stack([np.interp(np.arange(-20,1004)/976.,u,c) for c in p.T])
        ends.append(textile(line))
    t=np.clip(np.arange(-13,72)/56.,0.,1.)[:,None,None]
    result[y+1025:y+1110,x:x+1024]=np.rint(ends[0]+t*(ends[1]-ends[0]))
    uv=np.concatenate([old_uv[f],rear/(len(result)-1),local/(len(result)-1)])
    faces=np.vstack([a["f"][:len(keep)][keep],a["f"][len(keep):]])
    return faces,uv,result


def expand(src,out,sk,w):
    tree,raw=read_glb(src)
    clip,=tree["animations"]
    mesh,=tree["meshes"]
    part,=mesh["primitives"]
    rig,=tree["skins"]
    match=np.full(len(sk.names),-1)
    for i,slot in enumerate(rig["joints"]):
        name=tree["nodes"][slot]["name"].removeprefix("horse.")
        match[sk.names.index(name)]=i
    material=np.unique(accessor(tree,raw,part["attributes"]["TEXCOORD_1"]),axis=0)
    if len(material)!=1:raise ValueError("Check coat material")
    channel,=[c for c in clip["channels"] if c["target"]["path"]=="weights"]
    stream=clip["samplers"][channel["sampler"]]
    if len(accessor(tree,raw,stream["input"]))!=len(w)+1:raise ValueError("Wrong length")
    binary=put(tree,raw,{stream["output"]:np.vstack([w,w[0]]).reshape(-1,1)})
    while len(part["targets"])<w.shape[1]:
        part["targets"].append({k:append_array(tree,binary,np.zeros((1,3)),"VEC3") for k in ("POSITION","NORMAL")})
    mesh["weights"]=[0.]*w.shape[1]
    mesh["extras"]["targetNames"]=[f"Gait.{i:02}" for i in range(w.shape[1])]
    save_glb(tree,binary,out)
    return replace(sk,ids=match[sk.ids]),material


def split_uv(f,coords):
    items=np.column_stack([f.ravel(),coords.reshape(-1,2).astype(np.float32)])
    labels,index=np.unique(items,axis=0,return_inverse=True)
    split=labels[:,0].astype(int)
    tri=index.reshape(-1,3)
    if not np.array_equal(split[tri],f):raise ValueError("Invalid UV split")
    return split,tri,labels[:,1:]


def write_horse(file,out,rig,ids,tri,uv,image):
    sk=Skin.load(rig/"skin.npz")
    with np.load(rig/"correction.npz") as p:
        mesh=trimesh.Trimesh(p["base"],np.load(rig/"surface.npz")["f"],process=False)
        with TemporaryDirectory(dir=out.parent) as temp:
            path=Path(temp)/"rig.glb"
            skin,mat=expand(file,path,sk,p["weights"])
            if (skin.ids[ids][skin.weights[ids]>0]<0).any():raise ValueError("Foreign joint")
            staged=Path(temp)/"stage.glb"
            encode(path,staged,mesh,skin,p["shape"],ids,tri,uv,float(p["scale"]),material=np.tile(mat,(len(ids),1)))
            tree,raw=read_glb(staged)
            raw,count=atlas(tree,raw,image)
            save_glb(tree,raw,out)
    return dict(joints=len(tree["skins"][0]["joints"]),texels=count,frames=45,meshes=["Horse"])


def hem(loc):
    # Median blue boundaries measured in the original views. The two sides
    # move differently at key zero. Interpolate over the occluded pole.
    x,y,z=loc.T
    h=[62.,71.,80.,95.,105.,115.,125.,132.]
    left=np.interp(z,h,[-52.,-54.,-58.,-61.5,-61.5,-63.5,-65.5,-67.])
    right=np.interp(z,h,[-65.,-67.,-68.5,-66.5,-66.5,-66.5,-67.5,-67.])
    side=np.clip(.5+x/25.,0.,1.)
    return y-left-(right-left)*side


def tailor(image,hit,loc):
    # Register the textile across the original and new UV charts in 3D,
    # including the bridge itself. Do not mix the different materials.
    x,y,z=loc.T
    border=hem(loc)
    src=image[hit].astype(float)
    r,g,b=src.T
    coat=(border>11.)&(border<26.)&(b<r-6.)&(z>61.)&(z<134.)
    mask=(y>-84.)&(border<16.)&(z>61.)
    if np.count_nonzero(coat)<40:raise ValueError("Check flank colour")
    coords=np.column_stack([x*.57,z,22.*np.sign(x),np.clip(border,0.,20.)*.17])
    nn=cKDTree(coords[coat]).query(coords[mask],k=21)[1]
    near=np.median(src[coat][nn],axis=1)
    d=border[mask,None]
    alpha=np.clip((d-6.)/10.,0.,1.)*(b[mask]<r[mask]+6.)[:,None]
    fur=near+alpha*(src[mask]-near)
    blue=textile(loc[mask])
    edge=np.clip(.5+d*.65,0.,1.)
    # Fade into the existing cloth before the next strip of harness.
    fabric=blue+(src[mask]-blue)*np.clip((-y[mask,None]-76.)/8.,0.,1.)
    shadow=1.-.33*np.exp(-((d+.84)/1.31)**2)
    result=image.copy()
    src[mask]=((1.-edge)*fabric+edge*fur)*shadow
    result[hit]=np.clip(np.rint(src),0,255).astype(np.uint8)
    return result


def calibrate(seq,assembly,roles,ids,tri,uv,image):
    from refine_color import projected_samples
    from refine_cart_views import Kernels
    from refine_phase_colour import estimate,balance
    # Keep occluders in the depth buffer, but outside the UV domain.
    faces=assembly["f"]
    other=faces[roles[faces[:,0]]!="Horse"]
    fixed,idx=np.unique(other,return_inverse=True)
    mask=np.r_[ids,fixed]
    all_tri=np.vstack([tri,len(ids)+idx.reshape(-1,3)])
    coords=np.vstack([uv,np.full((len(fixed),2),-1.)])
    pts=assembly["q"][:,mask]*seq.orbit.meters_per_pixel
    rays,_,links=projected_samples(seq,30,pts,all_tri,coords,image,45,80000000,temporal=True)
    k=Kernels()
    hit,loc,_=mapped(assembly["q"][0,ids],np.ascontiguousarray(tri,np.int32),
                     np.ascontiguousarray(uv,np.float32),len(image))
    image=tailor(image,hit,loc)
    before=estimate(k,rays,links,image)
    print("visible horse",len(rays),before,flush=True)
    # A mismatch in the game sprite can otherwise paint decorative trim on
    # the hip. Preserve the material class and constrain changes on the flank.
    result=balance(k,rays,links,image,image,np.ones(image.shape[:2],bool),.14,48,76)
    x,y,z=loc.T
    original=image[hit].astype(float)
    change=result[hit].astype(float)-original
    weight=np.full(len(y),.90)
    cloth=original[:,2]>original[:,0]+24.
    # Limit new blue/ochre marks in the hidden region at the shafts.
    pole=(abs(z+.39*y-70.)<11.)&(abs(x)>16.)&(y<-12.)
    upper=(z>69.)&(y>-70.)
    weight[upper]=.74
    weight[cloth]=.85
    weight[pole]=.16
    weight[abs(hem(loc))<2.]=.26
    # The brush and inner legs are almost fully occluded by the carriage.
    # Preserve the cavalry colours there and reject isolated dark/blue leaks.
    weight[(y>-19.)&(z>41.)]=.08
    weight[(z<67.)&(y>-89.)]=.56
    weight[(z>103.)&(y>-49.)]=.49
    weight[y<-90.]=0.
    neutral=change.mean(1)
    tint=change-neutral[:,None]
    bound=np.where(cloth,19.,np.where(z<69.,6.,16.))[:,None]
    neutral=np.where(z<69.,np.clip(neutral,-25.,10.),neutral)
    neutral[cloth]=np.clip(neutral[cloth],-24.,14.)
    amount=neutral[:,None]+np.clip(tint,-bound,bound)
    patch=image.copy()
    patch[hit]=np.clip(np.rint(original+amount*weight[:,None]),0,255).astype(np.uint8)
    after=estimate(k,rays,links,patch)
    print("new texture",after,flush=True)
    if not after[0]<before[0]:raise ValueError("Check colour")
    return patch,dict(pixels=len(rays),before=before,after=after)


def build(rig,actors,dest,colour=False):
    rec=checked(rig,"result.json")
    old=checked(actors,"actors.json")
    src=output_folder(rec["parent"],rig.name)
    donor=output_folder(rec["donor"],"heavy_cavalry")
    if old["source"]!=rec["source"] or sha(donor/"result.json")!=rec["reference"]:raise ValueError("Unknown input")
    stage=Stage(src,actors)
    assembly=dict(np.load(rig/"bridge.npz"))
    assembly["f"]=np.load(rig/"surface.npz")["f"]
    assembly["q"]=np.load(rig/"correction.npz")["points"]
    f,donor_uv,image=donor_data(donor)
    tag=np.load(src/"standing.npz")["roles"]
    cells=np.load(src/"surface.npz")["f"]
    mask=tag[cells[:,0]]=="Horse"
    ids,old_tri,old_uv,old_image=stage.actors["horse"]
    if not np.array_equal(ids[old_tri],cells[mask]):raise ValueError("Changed source order")
    a=assembly
    whole=assembly["f"][len(a["ai"]):len(a["ai"])+len(a["bi"])]-len(a["a"])
    if not np.array_equal(a["b"][whole],f[a["bi"]]):raise ValueError("Changed donor order")
    faces,coords,tex=texture(assembly,(ids,old_tri,old_uv),dict(uv=donor_uv,tex=image),dict(mask=mask,image=old_image))
    split,tri,uv=split_uv(faces,coords)
    audit=None
    if colour:tex,audit=calibrate(stage.seq,assembly,np.load(rig/"standing.npz")["roles"],split,tri,uv,tex)
    dest.mkdir(exist_ok=False,parents=True)
    paths={key:dest/(key+".glb") for key in ACTORS}
    objects=old["objects"].copy()
    for key,path in paths.items():
        if key=="horse":objects[key]=write_horse(actors/path.name,path,rig,split,tri,uv,tex)
        else:
            copyfile(actors/path.name,path)
            if sha(path)!=objects[key]["file"]:raise ValueError("Changed "+key)
        validate_export(dest,key)
        objects[key]["file"]=sha(path)
    scene=combine(paths,dest/"assembly.glb",stage.plate)
    if scene!=old["scene"]:raise ValueError("Assembly changed")
    validate_export(dest,"assembly")
    save(dest/"split.json",dict(objects=objects,scene=scene))
    run_blender("refine_actor_blender.py",rig,dest,stage.seq.unit.ms)
    check=read(dest/"split.motion.json")
    print(check,flush=True)
    save(dest/"actors.json",dict(source=sha(rig/"result.json"),rig=rig.parent.name,parent=rec["parent"],
         previous=actors.parent.name,colour=audit,donor=rec["donor"],objects=objects,scene=scene,contact=old["contact"],checks=check,
         files={p.name:sha(p) for p in dest.iterdir()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("rig","actors","dest"):parser.add_argument(arg)
    parser.add_argument('--colour',action='store_true')
    args=parser.parse_args()
    if args.colour:
        from refine_cart_views import light
        light()
    else:throttle(2)
    build(*(output_folder(path,"chariot_archer") for path in (args.rig,args.actors,args.dest)),colour=args.colour)