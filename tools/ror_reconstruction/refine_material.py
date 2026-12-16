"""An isolated glTF 2.0 experiment. Change ONLY the response to light on the two wheels."""
import argparse
from io import BytesIO
import json

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from audit_export import validate
from night_worker import VALIDATOR,throttle,sha,save
from refine_correct_glb import append_array
from refine_fit import Skin
from refine_rolling import controls
from refine_source import output_folder
from rig_gltf import read_glb,save_glb,read_mesh


def material_map(n=256,estimated=False,rim_finish=False):
    """Green is roughness and blue is metallic, both linear in glTF."""
    r=(np.arange(n)+.5)*50./n
    iron=np.clip((r-42.1)/1.1,0.,1.)
    rough=np.where(r<7.,.34,.32)*(1-iron)+.245*iron
    metal=.88+.09*iron
    if estimated:
        rough=.425*(1.-iron)+.305*iron
        metal=.97+.02*iron
        if rim_finish:
            rough=.425*(1.-iron)+.50*iron
            metal=.97*(1.-iron)+.77*iron
    packed=np.zeros((n,n,3),np.uint8)
    packed[:]=[255,230,0]
    packed[:n//2,:,1]=np.rint(rough*255)
    packed[:n//2,:,2]=np.rint(metal*255)
    return packed


def wheel_mapping(vertices,skin,meta):
    """Second coordinates are constant on the body and radial around the wheel axle."""
    uv=np.tile([.5,.75],(len(vertices),1))
    for j in controls(skin):
        sel=skin.ids[:,0]==j
        if not sel.any() or not np.allclose(skin.weights[sel,0],1.):raise ValueError("Non-rigid axle")
        yz=vertices[sel,1:]-skin.joints[j,1:]
        t=np.clip((np.linalg.norm(yz,axis=1)-7.)/meta["fade"],0.,1.)
        yz-=(t*t*(3.-2.*t))[:,None]*np.asarray(meta["shift"])
        uv[sel,0]=np.linalg.norm(yz,axis=1)/50.
        uv[sel,1]=.25
    if uv.max()>1.:raise ValueError("Radius outside material chart")
    return uv


def colours(samples,palette):
    """Estimate two bright swatches from the development views only, excluding team colors."""
    rgb=samples[:,3:6]
    codes=np.array([65536,256,1])
    normal=np.isin(rgb@codes,palette[:,:3]@codes)
    r=samples[:,2]*(50./255.)
    base=normal&np.isin(samples[:,0],[0,16,2,18])&(samples[:,1]%2==0)
    out=[]
    for part in [(r>10.)&(r<38.),(r>=43.)]:
        q=rgb[base&part]
        if len(q)<500:raise ValueError("Insufficient reference coverage")
        light=q@[.2126,.7152,.0722]
        lo,hi=np.percentile(light,[92,99])
        out.append(np.mean(q[(light>=lo)&(light<=hi)],axis=0))
    return np.array(out)


def collect(seq,glb,uv):
    """Match visible wheel samples to the registered game pixels in four fitting views."""
    from night_hull import native,render
    from night_review import playback
    from refine_rim_review import focus
    from refine_source import ROOT
    o=seq.orbit
    X,F,_,_,_=playback(glb)
    tex=np.asarray([[[0,0,0],[255,0,0]],[[0,255,0],[255,255,0]]],np.uint8)
    lib=native(ROOT)
    rows=[]
    for d in [0,16,2,18]:
        l,t,r,b=focus(seq.unit.name,o,d)
        for p in range(0,seq.period,2):
            V=X[p]/o.meters_per_pixel@o.basis(d,30).T
            V[:,:2]+=o.anchor
            chart=render(lib,V,F,np.ascontiguousarray(uv,np.float32),tex,o.canvas_size)[t:b,l:r]
            original=np.array(seq.frame(d,p))[t:b,l:r]
            mask=(chart[:,:,3]==255)&(chart[:,:,1]<110)&(original[:,:,3]>127)
            rows.append(np.column_stack([np.tile([d,p],(mask.sum(),1)),chart[mask,0],original[mask,:3]]))
    return np.vstack(rows)


def calibrated(original,tree,binary,uv,swatches,grain=False):
    """Keep the original pixels for all non-wheel triangles. Append a radial strip."""
    from rig_gltf import accessor
    base=read_mesh(original)[-1]
    n=len(base)
    if base.shape!=(n,n,3):raise ValueError("Expected square atlas")
    raw=accessor(tree,binary,tree["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"])
    w=n*2
    full=np.pad(base,[(0,n),(0,n),(0,0)],mode="edge")
    r=(np.arange(w)+.5)*50./w
    t=np.clip((r-42.1)/1.1,0.,1.)[:,None]
    band=(1.-t)*swatches[0]+t*swatches[1]
    full[:,n+32:]=np.rint(band)[:,None,:].astype(np.uint8)
    raw[:]=raw*n/w
    wheels=uv[:,1]<.5
    if grain:
        # Keep the original spatial detail. Increase the reflectance of warm and cool
        # regions separately according to brightness in the source highlights.
        linear=base.astype(float)
        warm=np.clip((linear[:,:,0]-linear[:,:,2]-8.)/28.,0.,1.)
        key=swatches@[.2126,.7152,.0722]
        gain=(key[0]/67.)*warm+(key[1]/77.)*(1.-warm)
        layer=np.clip(np.rint(linear*gain[:,:,None]),0,255).astype(np.uint8)
        full[:n,n:]=layer
        full[n:,n:]=layer[-1:]
        raw[wheels,0]+=.5
    else:
        raw[wheels,0]=(n+80.)/w
        raw[wheels,1]=uv[wheels,0]
    attrs=tree["meshes"][0]["primitives"][0]["attributes"]
    tree["accessors"][attrs["TEXCOORD_0"]].update(min=raw.min(0).tolist(),max=raw.max(0).tolist())
    # The original image buffer view can be replaced without affecting other data.
    stream=BytesIO()
    Image.fromarray(full).save(stream,format="PNG")
    img=tree["images"][0]
    entry=tree["bufferViews"][img["bufferView"]]
    entry.update(byteOffset=len(binary),byteLength=stream.tell())
    binary.extend(stream.getvalue())
    binary.extend(bytes((-len(binary))%4))


def wheel_material(tree,binary,uv,estimate,rim_finish):
    part,=tree["meshes"][0]["primitives"]
    shared_finish(tree,binary,[(part,uv)],estimate,rim_finish)


def shared_finish(tree,binary,parts,estimate,rim_finish):
    mat,=tree["materials"]
    pbr=mat["pbrMetallicRoughness"]
    if len(tree["images"])!=1:raise ValueError("Unexpected atlas")
    for part,uv in parts:
        if "TEXCOORD_1" in part["attributes"]:raise ValueError("Extra UV set")
        slot=append_array(tree,binary,uv,"VEC2")
        tree["bufferViews"][-1]["target"]=34962
        part["attributes"]["TEXCOORD_1"]=slot
    buf=BytesIO()
    Image.fromarray(material_map(estimated=bool(estimate),rim_finish=rim_finish)).save(buf,format="PNG")
    blob=buf.getvalue()
    tree["bufferViews"].append(dict(buffer=0,byteOffset=len(binary),byteLength=len(blob)))
    binary.extend(blob)
    binary.extend(bytes((-len(blob))%4))
    tree["images"].append(dict(bufferView=len(tree["bufferViews"])-1,mimeType="image/png",name="Wheel MR"))
    samplers=tree.setdefault("samplers",[])
    samplers.append(dict(magFilter=9729,minFilter=9729,wrapS=33071,wrapT=33071))
    tree["textures"].append(dict(source=len(tree["images"])-1,sampler=len(samplers)-1))
    # Preserve the body's precise 0.9 factor with an 8-bit green channel.
    pbr.update(roughnessFactor=.9*255/230,metallicFactor=1.,
               metallicRoughnessTexture=dict(index=len(tree["textures"])-1,texCoord=1))


def apply(source,version,estimate=None,grain=False,rim_finish=False):
    if rim_finish and not grain:raise ValueError("Expected textured wheels")
    if grain and not estimate:raise ValueError("Reference samples required")
    name="chariot_archer"
    src=output_folder(source,name)
    dest=output_folder(version,name)
    if dest.exists():raise FileExistsError(dest)
    original=src/"walk.glb"
    report=json.loads((src/"report.json").read_bytes())
    if sha(original)!=report["hashes"]["walk.glb"]:raise ValueError("Invalid source")
    meta=json.loads((src/"corrective.json").read_bytes())["attachment"]["rim"]
    tree,data=read_glb(original)
    part,=tree["meshes"][0]["primitives"]
    mat,=tree["materials"]
    pbr=mat["pbrMetallicRoughness"]
    if len(tree["images"])!=1 or "TEXCOORD_1" in part["attributes"]:raise ValueError("Unexpected atlas")
    xyz,_,faces,_,_=read_mesh(original)
    with np.load(src/"correction.npz") as pack:
        dist,weld=cKDTree(pack["base"]).query(xyz/float(pack["scale"]))
        if dist.max()>.0004:raise ValueError("Invalid weld")
        uv=wheel_mapping(pack["base"],Skin.load(src/"skin.npz"),meta)[weld]
    if np.ptp(uv[faces,1],axis=1).any():raise ValueError("Shared material across disconnected parts")
    swatches=None
    binary=bytearray(data)
    if estimate:
        from sprites import palette
        from refine_source import discover,ASSETS,PixelCentre
        unit=discover(ASSETS)[name]
        if estimate=="direct":
            values=collect(PixelCentre(unit),original,uv)
        else:
            with np.load(output_folder(estimate,name)/"samples.npz") as pack:
                if str(pack["glb"])!=sha(original):raise ValueError("Wrong reference")
                values=pack["pixels"][:,[0,1,2,9,10,11]]
        swatches=colours(values,palette(unit.palettes[0]))
        calibrated(original,tree,binary,uv,swatches,grain)
        print("measured bright range",swatches,flush=True)
    wheel_material(tree,binary,uv,bool(estimate),rim_finish)
    dest.mkdir(parents=True)
    file=dest/"walk.glb"
    save_glb(tree,binary,file)
    updated,stream=read_glb(file)
    if not estimate and stream[:len(data)]!=data:raise ValueError("Changed original payload")
    if any(not np.array_equal(a,b) for a,b in zip(read_mesh(original)[:3],read_mesh(file)[:3],strict=True)):
        raise ValueError("Geometry, UV0 or original atlas changed")
    base,_=read_glb(original)
    from rig_gltf import accessor
    uv_source=part["attributes"]["TEXCOORD_0"]
    for i in range(len(base["accessors"])):
        if estimate and i==uv_source:continue
        if not np.array_equal(accessor(base,data,i),accessor(updated,stream,i)):
            raise ValueError(f"Original values changed in {i}")
    if estimate:
        body=uv[:,1]>.5
        a,tex0=read_mesh(original)[-2:]
        b,tex1=read_mesh(file)[-2:]
        if (not np.array_equal(tex0,tex1[:len(tex0),:len(tex0)]) or
                not np.allclose(a[body]*len(tex0),b[body]*len(tex1),atol=.0002,rtol=0.)):
            raise ValueError("Body atlas changed")
    for k in ("skins","animations","nodes"):
        if base[k]!=updated[k]:raise ValueError("Rig changed")
    checks=validate(file,VALIDATOR,dest/"validation.json")
    if checks["numErrors"]:raise ValueError("glTF validation failed")
    print(checks.get("numWarnings"),flush=True)
    save(dest/"material.json",dict(source=source,glb=sha(file),original=sha(original),
        grain=grain,rim_finish=rim_finish,fixed_payload_bytes=None if estimate else len(data),uv_vertices=int((uv[:,1]<.5).sum()),
        hypothesis="Warm metallic spokes and a neutral metal rim under controlled light",
        wheel_metal=[.97,.77 if rim_finish else .99] if estimate else [.88,.97],
        wheel_roughness=[.425,.50 if rim_finish else .305] if estimate else [.32,.245],
        body=[0.,.9],atlas_unchanged=not estimate,colours=swatches.tolist() if estimate else None))
    print(file,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("version")
    parser.add_argument("--estimate",nargs="?",const="direct",help="Measure the original frames or reuse a matching sample cache")
    parser.add_argument("--grain",action="store_true")
    parser.add_argument("--rim-finish",action="store_true",help="Broaden the highlight on the outer band")
    throttle(1)
    apply(**vars(parser.parse_args()))