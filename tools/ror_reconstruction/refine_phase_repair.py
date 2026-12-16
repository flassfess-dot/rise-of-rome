"""Identify the actual lost raster samples before repeating the high-density motion check."""
import argparse
import time
import traceback

import numpy as np
from scipy.spatial import cKDTree
import torch

from night_hull import native
from night_review import playback
from night_worker import sha
from refine_action_driver_exact import evaluate,failures
from refine_asset_diagnose import entries
from refine_cart_views import light
from refine_silhouette_fit import fit,read
from refine_source import ROOT,ASSETS,discover,output_folder
from rig_gltf import read_mesh,read_glb,accessor,joint_frames


class Probe:
    def __init__(self,seq,mesh,seed):
        folder=output_folder(seed["version"],seq.unit.name)
        path=folder/"walk.glb"
        self.lib=native(ROOT)
        self.seq=seq
        self.scale=seq.orbit.meters_per_pixel
        self.original=playback(path)
        self.ref=np.asarray(read(folder/"scores.json")["values"])[:,:,1,0]
        self.v=read_mesh(path)[0]
        dist,self.weld=cKDTree(mesh.vertices).query(self.v/self.scale)
        if dist.max()>.0004 or len(np.unique(self.weld))!=len(mesh.vertices):raise ValueError("Check seam")
        doc,buf=read_glb(path)
        attr=doc["meshes"][0]["primitives"][0]["attributes"]
        self.joints=accessor(doc,buf,attr["JOINTS_0"])
        self.weights=accessor(doc,buf,attr["WEIGHTS_0"])
        self.rot,self.pos=joint_frames(doc,buf)
        self.history=[]

    def frame(self,i,x):
        # Match GLB quantisation and the independent CPU player's operation order.
        v=self.v+(x[self.weld].astype(np.float64)*self.scale).astype(np.float32)
        ids=self.joints
        return (self.weights[:,:,None]*(np.einsum("vkij,vj->vki",self.rot[i][ids],v)+self.pos[i][ids])).sum(1)

    def track(self,q):
        if len(q)!=len(self.rot):raise ValueError("Incomplete keys")
        return (np.stack([self.frame(i,x) for i,x in enumerate(q)]),*self.original[1:])

    def inspect(self,q):
        trial=self.track(q)
        score=evaluate(self.lib,self.seq,trial)
        change=score-self.ref
        self.phases={}
        bad,misses=failures(self.lib,self.seq,self.original,trial,self.ref,score,self.weld,by_phase=self.phases)
        self.history.append(dict(worse=int((change<0).sum()),better=int((change>0).sum()),
            difference=float(change.mean()),lowest=float(change.min()),lost=len(misses),vertices=bad.tolist(),
            phases={str(i):sorted(ids) for i,ids in self.phases.items()}))
        if (change<0).any() and not len(bad):raise ValueError("Could not locate a lost sample")
        self.score=score
        return bad


def run(baseline,previous,initial,out,names,relaxed=False,search=False,restore=None,threshold=0.):
    rows={r[0]:r for r in entries(baseline)[1]}
    parents={r[0]:r for r in entries(previous)[1]}
    units=discover(ASSETS)
    review=[]
    for name in names:
        begin=time.monotonic()
        try:
            seed=output_folder(initial,name)
            settings=read(seed/"fit.json")
            dest=output_folder(out,name)
            if dest.exists():
                proof=read(dest/"fit.json")
                if (proof["recovery"].get("threshold",0.)!=threshold
                        or proof["recovery"].get("restore")!=({str(k):v for k,v in restore.items()} if restore else None)
                        or proof["recovery"].get("search",False)!=search or proof["recovery"].get("relaxed",False)!=relaxed
                        or proof["correction"]!=sha(dest/"correction.npz") or proof["recovery"]["input"]!=sha(seed/"fit.json")
                        or proof["recovery"]["projected"]!=sha(dest/"projected.npy")
                        or proof["source"]!=rows[name][-1] or proof["phase_reference"]["digest"]!=parents[name][-1]):
                    raise ValueError("Stale repair")
            else:
                fit(rows[name],units[name],dest,settings["steps"],settings["cap"],margin=settings["margin"],
                    previous=parents[name],smoothing=settings.get("smoothing",0.),retry=seed,relaxed=relaxed,search=search,restore=restore,threshold=threshold)
            proof=read(dest/"fit.json")
            item=proof["recovery"]["history"][-1]
            print("verified",name,item["better"],item["worse"],item["difference"],round(time.monotonic()-begin,1),flush=True)
        except (ValueError,RuntimeError,OSError) as exc:
            review.append(name)
            print("Needs review",name,str(exc),flush=True)
            traceback.print_exc()
        finally:torch.cuda.empty_cache()
    if review:
        print("Needs review",review,flush=True)
        raise SystemExit(2)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("baseline","previous","initial","output"):parser.add_argument(key)
    parser.add_argument("names",nargs="+")
    parser.add_argument("--relaxed",action="store_true",help="Reproject restored samples against all the same motion and topology limits")
    parser.add_argument("--search",action="store_true",help="Re-score small silhouette steps before restoring a key")
    parser.add_argument("--restore",nargs="+",type=int,help="Single imported key (zero-based), then welded vertex IDs from Blender")
    parser.add_argument("--threshold",type=float,default=0.,help="Revisit up to 12 isolated low-scoring keys of a repaired fit")
    args=parser.parse_args()
    if args.restore and (len(args.names)!=1 or len(args.restore)<4):parser.error("Use a single rig with a contact patch")
    restore={args.restore[0]:sorted(set(args.restore[1:]))} if args.restore else None
    light()
    run(args.baseline,args.previous,args.initial,args.output,args.names,args.relaxed,args.search,restore,args.threshold)