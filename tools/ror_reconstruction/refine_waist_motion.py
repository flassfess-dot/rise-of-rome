"""Evaluate motion of exported skin on the eight views withheld from the belt fit."""
import argparse
import numpy as np
import torch

from night_review import playback
from night_worker import save,sha
from refine_action_bundle import checked
from refine_cart_views import light,gpu
from refine_silhouette_fit import read
from refine_source import output_folder
from refine_waist_sources import UNITS,SIZE
from refine_waist_track import HELD,mesh_data


def actual(folder):
    pack,_,_,weld=mesh_data(folder)
    xyz=playback(folder/"walk.glb")[0]/float(pack["scale"])
    check=float(abs(xyz-pack["points"][:,weld]).max())
    if check>.001:raise ValueError("GLB playback deviates from fit")
    return xyz[:,np.unique(weld,return_index=True)[1]],check


def scores(errors,d):
    pick=np.isin(d,HELD)
    if not all(np.any(d==v) for v in HELD):raise ValueError("Missing validation cameras")
    before,after=errors[:,:,pick].mean(2)
    return dict(count=int(pick.sum()),before=float(before.mean()),after=float(after.mean()),
        improved=int((before>after).sum()),per_phase=np.stack((before,after),1).tolist(),
        views={str(v):errors[:,:,d==v].mean((1,2)).tolist() for v in HELD})


def measure(source,guide,model,dest):
    record=checked(model,"result.json")
    reg=checked(guide,"registration.json")
    prior=output_folder(record["parent"],model.name)
    if (sha(prior/"assembly.glb")!=record["source"] or sha(prior/"result.json")!=reg["source"] or
        sha(source/"data.json")!=reg["atlas"] or reg["cameras"]!=list(HELD)):
        raise ValueError("Registration inputs do not match model")
    index=read(source/"data.json")
    row,=[r for r in index["sheets"] if r["action"]=="walk" and r["scale"]==4]
    if sha(source/row["crops"])!=row["sha256"] or sha(source/"cameras.npz")!=index["cameras"]:
        raise ValueError("Cached sheet changed")
    with np.load(guide/"belt.npz") as pack:tri,w,d,xy=[pack[f] for f in ("tri","w","d","xy")]
    cams=np.load(source/"cameras.npz")["cams"]
    pics=np.load(source/row["crops"])
    raw=gpu(pics.transpose(1,4,0,2,3)[:,:3]).reshape(45,3,32*SIZE,SIZE)
    anchor=gpu(pics[d,0,xy[:,1],xy[:,0],:3])
    stats=[]
    deviations=[]
    for folder in (prior,model):
        inputs,check=actual(folder)
        deviations.append(check)
        p=np.einsum("ni,tnij->tnj",w,inputs[:,tri])
        # Each candidate predicts the displacement of the same pixels from phase one.
        slide=np.einsum("nij,tnj->tni",cams[d,:2,:3],p-p[:1])
        moved=slide+xy
        moved[:,:,1]+=d[None]*SIZE
        grid=gpu((moved+.5)/[SIZE,32*SIZE])*2.-1.
        y=torch.nn.functional.grid_sample(raw,grid[:,None],align_corners=False)[:,:,0].transpose(1,2)
        stats.append((y-anchor).abs().mean(2).cpu().numpy())
    report=scores(np.stack(stats),d)
    dest.mkdir(exist_ok=False,parents=True)
    save(dest/"motion.json",dict(unit=model.name,model=sha(model/"result.json"),
        registration=sha(guide/"registration.json"),deviations=deviations,scores=report))
    print(model.name,report["before"],report["after"],report["improved"],deviations,report["views"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("source","guide","model","output"):parser.add_argument(arg)
    parser.add_argument("names",nargs="+",choices=UNITS)
    args=parser.parse_args()
    light()
    for name in args.names:
        measure(*(output_folder(path,name) for path in (args.source,args.guide,args.model,args.output)))