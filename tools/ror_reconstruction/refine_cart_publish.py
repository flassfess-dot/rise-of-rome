"""Install a single RGB texture without rewriting animation, indices, materials or UVs."""
from copy import deepcopy
from io import BytesIO

import numpy as np
from PIL import Image

from rig_gltf import read_glb,save_glb


def colour_view(tree):
    ids=set()
    for mesh in tree["meshes"]:
        for part in mesh["primitives"]:
            pbr=tree["materials"][part["material"]]["pbrMetallicRoughness"]
            texture=tree["textures"][pbr["baseColorTexture"]["index"]]
            ids.add(texture["source"])
    if len(ids)!=1:raise ValueError("Check shared base colour")
    i=ids.pop()
    image=tree["images"][i]
    if image["mimeType"]!="image/png":raise ValueError("Expected embedded PNG")
    key=image["bufferView"]
    if (sum(entry.get("bufferView")==key for entry in tree["images"])!=1
            or any(attr.get("bufferView")==key for attr in tree["accessors"])):
        raise ValueError("Atlas shares a buffer view")
    return key


def span(tree,i):
    v=tree["bufferViews"][i]
    start=v.get("byteOffset",0)
    return start,start+v["byteLength"]


def pixels(tree,data):
    a,b=span(tree,colour_view(tree))
    with Image.open(BytesIO(data[a:b])) as image:
        if image.mode!="RGB":raise ValueError("An opaque RGB texture is required")
        return np.asarray(image).copy()


def signature(tree,data):
    """Normalise offsets and image length, retaining the exact bytes of all other views."""
    clean=deepcopy(tree)
    k=colour_view(clean)
    clean["buffers"][0].pop("byteLength")
    clean["bufferViews"][k].pop("byteLength")
    fixed=[]
    for i,view in enumerate(clean["bufferViews"]):
        view.pop("byteOffset",None)
        if i!=k:
            a,b=span(tree,i)
            fixed.append(data[a:b])
    return clean,fixed


def install(source,dest,before,after,allowed):
    tree,data=read_glb(source)
    if dest.exists():raise FileExistsError(dest)
    if (after.shape!=before.shape or after.dtype!=np.uint8 or allowed.dtype!=bool
            or allowed.shape!=before.shape[:2] or not np.array_equal(pixels(tree,data),before)
            or np.any(after[~allowed]!=before[~allowed]) or np.array_equal(before,after)):
        raise ValueError("Unexpected atlas mutation")
    baseline=signature(tree,data)
    k=colour_view(tree)
    a,b=span(tree,k)
    end=(b+3)//4*4
    image=BytesIO()
    Image.fromarray(after).save(image,format="PNG")
    content=image.getvalue()
    patch=content+bytes((-len(content))%4)
    for i,view in enumerate(tree["bufferViews"]):
        c,d=span(tree,i)
        if i!=k and c<end and d>a:raise ValueError("Overlapping buffer views")
        if c>=end:view["byteOffset"]=c+len(patch)-(end-a)
    tree["bufferViews"][k]["byteLength"]=len(content)
    save_glb(tree,data[:a]+patch+data[end:],dest)
    updated,buf=read_glb(dest)
    if signature(updated,buf)!=baseline or not np.array_equal(pixels(updated,buf),after):
        raise ValueError("Geometry, motion or material mismatch")
    return len(baseline[1])


def stage(previous,name):
    from refine_source import output_folder
    from night_worker import sha
    from refine_suite import verified
    import json
    folder=output_folder(previous,name)
    checks=json.loads((folder/"verified.json").read_bytes())
    original=output_folder(checks["source"],name)
    if (not verified(original) or sha(folder/"assembly.glb")!=checks["parts"]["output"]
            or sha(original/"walk.glb")!=checks["parts"]["source"]
            or checks["motion"]["glb"]!=checks["parts"]["source"]
            or checks["dense"]["glb"]!=checks["parts"]["source"]
            or checks["motion"]["hits"] or checks["dense"]["total"] or checks["motion"]["partial"]):
        raise ValueError("Check published assembly and motion audit")
    return folder,original,checks


def measure(seq,track,canvas,reference):
    from night_hull import native,render
    from refine_source import ROOT
    from night_review import similarity
    from PIL import Image
    lib=native(ROOT)
    o=seq.orbit
    pts,faces,uv,_,_=track
    result=np.empty((32,seq.period))
    for d in range(32):
        basis=o.basis(d,30)
        for p,frame in enumerate(pts):
            q=frame/o.meters_per_pixel@basis.T
            q[:,:2]+=o.anchor
            image=Image.fromarray(render(lib,q,faces,uv,canvas,o.canvas_size))
            iou,error=similarity(seq.frame(d,p),image)
            if abs(iou-reference[d,p,0])>1.e-7:raise ValueError(f"Different silhouette at {d} / {p}")
            result[d,p]=error
    return result


def compare_samples(tile,candidate,rays):
    from refine_cart_palette import predict
    direction=rays[:,6].astype(int)
    def score(patch):
        diff=np.abs(predict(patch,rays)-rays[:,2:5]).mean(1)
        return np.bincount(direction,weights=diff*rays[:,5],minlength=32)/np.bincount(direction,weights=rays[:,5],minlength=32)
    matrix=np.column_stack([score(tile),score(candidate)])
    if not np.isfinite(matrix).all():raise ValueError("Incomplete views")
    return matrix


def export(previous,output,name,detail=False,highlights=False,grain=False,garment=False):
    import json,csv
    from night_worker import sha,save,VALIDATOR
    from night_review import playback
    from audit_export import validate
    from refine_cart_views import Kernels
    from refine_cart_palette import observations,setup,chart
    from refine_source import PixelCentre,discover,ASSETS,output_folder
    from refine_cart_angles import read
    if garment:grain=detail=True
    folder,src,checks=stage(previous,name)
    destination=output_folder(output,name)
    if destination.exists():raise FileExistsError(destination)
    seq=PixelCentre(discover(ASSETS)[name])
    track=playback(src/"walk.glb")
    parts=setup(src)
    kind,f,uv,tex=parts
    rays,start=observations(seq,Kernels(),track,parts)
    codes=chart(kind,f,uv,len(tex),start)
    tile=tex[start:,start:]
    first=2 if detail else 3
    train=(rays[:,6].astype(int)%4)!=first
    cv=fit(tile,codes,rays[train],detail)
    fitted=fit(tile,codes,rays,detail)
    extra={}
    held=np.arange(first,32,4)
    if grain:
        from refine_grain import upper_face,finish
        if highlights or not detail:raise ValueError("Grain includes its own highlight pass")
        geo=upper_face(seq,track,kind,start)
        cv2,_=finish(cv,rays[train],codes,name,geo)
        full,measurements=finish(fitted,rays,codes,name,geo)
        evaluation=compare_samples(cv,cv2,rays)[held]
        fitted_eval=compare_samples(fitted,full,rays)
        if evaluation[:,0].mean()<=evaluation[:,1].mean() or not (fitted_eval[:,0]>fitted_eval[:,1]).all():
            raise ValueError("Check held directions after the wood pass")
        extra=dict(grain=dict(held=evaluation.tolist(),fit=fitted_eval.tolist(),**measurements))
        cv,fitted=cv2,full
    elif highlights:
        from refine_cart_palette import reflectance_pass,blend_finish
        if not detail:raise ValueError("Highlights require the detail pass")
        def polish(base,r):
            return blend_finish(base,reflectance_pass(base,r,codes),codes)
        cv2=polish(cv,rays[train])
        full=polish(fitted,rays)
        evaluation=compare_samples(cv,cv2,rays)[held]
        fitted_eval=compare_samples(fitted,full,rays)
        if evaluation[:,0].mean()<=evaluation[:,1].mean() or not (fitted_eval[:,0]>fitted_eval[:,1]).all():
            raise ValueError("Check held directions after the highlight pass")
        extra=dict(highlights=dict(held=evaluation.tolist(),fit=fitted_eval.tolist()))
        cv,fitted=cv2,full
    check=compare_samples(tile,cv,rays)[held]
    broad=compare_samples(tile,fitted,rays)
    if check[:,0].mean()<=check[:,1].mean() or not (broad[:,0]>broad[:,1]).all():
        raise ValueError("Check view generalisation")
    before=read(src)
    after=tex.copy()
    after[start:,start:]=fitted
    allowed=np.zeros(after.shape[:2],bool)
    allowed[start:,start:]=codes>0
    if garment:
        from refine_driver_paint import dress
        after,extra["garment"]=dress(src,seq,Kernels(),track,after,allowed,held)
    destination.mkdir(parents=True)
    file=destination/"assembly.glb"
    buffers=install(folder/"assembly.glb",file,tex,after,allowed)
    issues=validate(file,VALIDATOR,destination/"validation.json")
    if issues["numWarnings"] or issues["numErrors"]:raise ValueError("Invalid glTF")
    actual=pixels(*read_glb(file))
    new=measure(seq,track,actual,before)
    old=before[:,:,2]
    delta=new-old
    if not np.all(delta.mean(1)<0.):raise ValueError("Direction without colour gain")
    table=destination/"colour.csv"
    with table.open("x",encoding="utf-8-sig",newline="") as stream:
        writer=csv.writer(stream,delimiter=";")
        writer.writerow(["Ракурс","Фаза","Силуэт обеих версий, %","Ошибка RGB до","Ошибка RGB после"])
        for d in range(32):
            for p in range(seq.period):
                writer.writerow([f"D{d:02}",p+1,float(before[d,p,0])*100,float(old[d,p]),float(new[d,p])])
    stats=dict(before=float(old.mean()),after=float(new.mean()),improved=int((new<old).sum()),
               average_change=delta.mean(1).tolist(),worst_change=float(delta.max()),
               silhouette=float(before[:,:,0].mean()),minimum=float(before[:,:,0].min()))
    print(name,stats["before"],stats["after"],stats["improved"],"max",stats["worst_change"],"sample test",check.mean(0),flush=True)
    save(destination/"colour.json",dict(name=name,previous=previous,rig=checks["source"],scores=stats,
         source=sha(folder/"assembly.glb"),geometry=sha(src/"walk.glb"),period=seq.period,views=32,
         rigid_samples=int(np.rint(rays[:,5].astype(float).sum()*seq.period)),groups=len(rays),
         start=start,roles=sorted(np.unique(codes).tolist()),changed=int(np.any(after!=tex,axis=2).sum()),
         detail=detail,held_directions=held.tolist(),held=check.tolist(),fit=broad.tolist(),**extra,
         untouched_buffers=buffers,joints=checks["assembly"]["joints"],parts=checks["assembly"]["nodes"],
         files={p.name:sha(p) for p in (file,table,destination/"validation.json")}))


def fit(tile,codes,rays,detail=False):
    from refine_cart_palette import estimate,levels,apply_balanced,preserve_shading
    observed=estimate(tile,rays,codes,detail=detail)
    if detail:return preserve_shading(tile,observed,codes,rays)
    return levels(tile,apply_balanced(tile,observed,codes),rays,codes)


if __name__=="__main__":
    import argparse
    from refine_cart_views import light
    from refine_cart_gallery import UNITS
    parser=argparse.ArgumentParser()
    parser.add_argument("previous")
    parser.add_argument("output")
    parser.add_argument("names",nargs="*")
    parser.add_argument("--detail",action="store_true",help="Retain more local contrast on registered woodwork")
    surface=parser.add_mutually_exclusive_group()
    surface.add_argument("--garment",action="store_true",help="Include the grain pass and restore standing figures separately")
    surface.add_argument("--grain",action="store_true",help="Reconstruct board grain and denoise connected material regions")
    surface.add_argument("--highlights",action="store_true",help="Refine visible highlights and painted surfaces")
    args=parser.parse_args()
    light()
    for name in args.names or UNITS:
        if name not in UNITS:raise ValueError("Check cart family")
        export(args.previous,args.output,name,args.detail or args.highlights or args.grain,args.highlights,args.grain,args.garment)