"""Recheck one-pixel silhouette failures after quantization and actual GLB skinning."""
import argparse
import time
import numpy as np
from scipy.spatial import cKDTree
import torch

from night_hull import native,render
from night_review import playback
from night_worker import save,sha
from refine_asset_diagnose import entries
from refine_cart_views import light
from refine_contours import Kernels,gpu
from refine_coverage import update_shapes
from refine_fit import Skin
from refine_guard_correct import guard,soften
from refine_impact import sweep,windows
from refine_polish import load_surface
from refine_silhouette_fit import editable,inputs,read
from refine_source import ROOT,ASSETS,output_folder,discover
from rig_gltf import read_mesh


def face_hits(p,tri,x,y):
    # Match the signed area and tolerance of the independent CPU renderer.
    a,b,c=p[tri,:2].transpose(1,0,2)
    b=b-a
    c=c-a
    d=np.array([x,y],np.float32)-a
    det=b[:,0]*c[:,1]-c[:,0]*b[:,1]
    pick=abs(det)>=1e-8
    det=np.where(pick,det,1.)
    u=(d[:,0]*c[:,1]-c[:,0]*d[:,1])/det
    v=(d[:,1]*b[:,0]-b[:,1]*d[:,0])/det
    good=pick&(u>=-.00001)&(v>=-.00001)&(1.-u-v>=-.00001)
    return tri[good]


def failures(lib,seq,base,trial,reference,current,ids,*,by_phase=None):
    old,f,uv,tex,_=base
    if not np.array_equal(f,trial[1]):raise ValueError("Check triangle order")
    o=seq.orbit
    affected=[]
    bad=[]
    for d,i in np.argwhere(current<reference):
        def draw(pts):
            q=(pts[i]/o.meters_per_pixel)@o.basis(d,30).T
            q[:,:2]+=o.anchor
            q=q.astype(np.float32)
            return q,render(lib,q,f,uv,tex,o.canvas_size)[:,:,3]>127
        p,a=draw(old)
        q,b=draw(trial[0])
        target=np.asarray(seq.frame(d,i))[:,:,3]>127
        worse=(a==target)&(b!=target)
        for y,x in np.argwhere(worse):
            tris=face_hits(p if a[y,x] else q,f,x,y)
            if not len(tris):raise ValueError("Missed rasterized pixel")
            changed=ids[tris.ravel()].tolist()
            affected.extend(changed)
            if by_phase is not None:by_phase.setdefault(int(i),set()).update(changed)
            bad.append([int(d),int(i+1),int(x),int(y)])
    return np.unique(affected).astype(int),bad


def evaluate(lib,seq,track):
    o=seq.orbit
    pos,f,uv,tex,_=track
    score=np.empty((32,seq.period))
    for d in range(32):
        basis=o.basis(d,30)
        for i,v in enumerate(pos):
            q=(v/o.meters_per_pixel)@basis.T
            q[:,:2]+=o.anchor
            a=render(lib,q,f,uv,tex,o.canvas_size)[:,:,3]>127
            b=np.asarray(seq.frame(d,i).getchannel("A"))>127
            score[d,i]=(a&b).sum()/(a|b).sum()
    return score


def solve(baseline,original,fit,trial,out):
    t0=time.monotonic()
    name="chariot_archer"
    unit=discover(ASSETS)[name]
    row=next(r for r in entries(baseline)[1] if r[0]==name)
    src,seq,_=inputs(row,unit)
    a,b,c,d=[output_folder(v,name) for v in (original,fit,trial,out)]
    proof=read(b/"fit.json")
    for folder in (a,c):
        info=read(folder/"result.json")
        if info["source"]!=row[-1] or any(sha(folder/f)!=h for f,h in info["files"].items()):
            raise ValueError("Changed source")
    if (proof["registered"]!=sha(a/"assembly.glb") or info["fit"]!=sha(b/"fit.json")
            or proof["correction"]!=sha(c/"correction.npz")):raise ValueError("Check previous fit")
    scale=seq.orbit.meters_per_pixel
    mesh=load_surface(src,scale)
    skin=Skin.load(src/"skin.npz")
    with np.load(a/"correction.npz") as p:ref=p["shape"]
    with np.load(c/"correction.npz") as p:q,xyz=p["shape"],p["points"]
    checks=proof["checks"]
    with np.load(src/"standing.npz") as p:tags=p["roles"]
    with np.load(src/"correction.npz") as p:
        live=editable(p["base"],p["points"],p["shape"],tags)&(tags=="Driver")
        weights=p["weights"]
        parent=p["points"]
        initial=p["shape"]
    before,after=playback(a/"walk.glb"),playback(c/"walk.glb")
    gap,indices=cKDTree(mesh.vertices).query(read_mesh(a/"walk.glb")[0]/scale)
    if gap.max()>.0004 or not np.array_equal(before[2],after[2]):raise ValueError("Mesh mismatch")
    old,score=[np.asarray(read(path/"scores.json")["values"])[:,:,1,0] for path in (a,c)]
    d.mkdir(parents=True,exist_ok=False)
    lib=native(ROOT)
    k=Kernels()
    log=[]
    for attempt in range(7):
        affected,bad=failures(lib,seq,before,after,old,score,indices)
        print("replay",attempt,(score>old).sum(),(score<old).sum(),len(bad),len(affected),flush=True)
        if not len(affected):
            if (score<old).any():raise ValueError("Missing recovery indices")
            break
        if not live[affected].any():raise ValueError("No matching moving surface")
        log.append(dict(pixels=bad,vertices=affected.tolist()))
        live[affected]=False
        mask=torch.zeros(len(live),device='cuda',dtype=torch.bool)
        mask[affected]=True
        fade=soften(gpu(mesh.faces,torch.long),mask,3 if attempt<2 else 5).cpu().numpy()
        proposal=ref+(q-ref)*fade[None,:,None]
        q,xyz,checks=guard(mesh,skin,proposal,print,reference=ref,gradual=True,pinned=~live)
        if not np.array_equal(q[:,~live],ref[:,~live]):raise ValueError("Fixed vertex changed")
        stage=d/f"test{attempt}.glb"
        update_shapes(src/"walk.glb",stage,mesh,scale,initial,q)
        after=playback(stage)
        score=evaluate(lib,seq,after)
    else:raise ValueError("Repeated raster regression")
    contacts=read(src/"corrective.json")
    times=(contacts.get("interval") or contacts.get("coverage") or {}).get("times",[])
    times=windows(np.array(times)[:,None],seq.period) if times else []
    torch.cuda.empty_cache()
    if len(sweep(k,mesh,skin,q,128)) or (len(times) and len(sweep(k,mesh,skin,q,1024,times=times))):
        raise ValueError("Contact in intermediate pose")
    max_delta=float(np.linalg.norm(before[0]-after[0],axis=2).max()/scale)
    maximum=float(np.linalg.norm(xyz-parent,axis=2).max())
    if max_delta>.3802 or maximum>proof["cap"]+.0002:raise ValueError("Check displacement")
    np.savez(d/"correction.npz",base=mesh.vertices,shape=q,weights=weights,points=xyz,scale=scale)
    np.save(d/"projected.npy",score)
    proof.update(first_fit=sha(b/"fit.json"),correction=sha(d/"correction.npz"),checks=checks,
        protected=int((~live).sum()),maximum=maximum,restore=log,atlas_parent=original,
        overlay=sha(d/"projected.npy"),seconds=time.monotonic()-t0+proof["seconds"],
        increment=dict(better=int((score>old).sum()),worse=0,iou=float((score-old).mean()),displacement=max_delta))
    save(d/"fit.json",proof)
    print("Final exact projection",proof["increment"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("baseline","original","fit","trial","out"):parser.add_argument(name)
    args=parser.parse_args()
    light()
    solve(args.baseline,args.original,args.fit,args.trial,args.out)