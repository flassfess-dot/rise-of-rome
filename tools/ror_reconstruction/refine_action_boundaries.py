"""Rank persistent exterior disagreements without treating occluded pixels as skin or paint."""
import argparse
import csv
from io import StringIO
import numpy as np
from scipy import ndimage as ndi

from night_worker import sha,save,throttle
from refine_action_review import ACTIONS,NAMES,UNITS,inputs
from refine_source import output_folder
from rig_gltf import read_glb,accessor


def landmarks(folder,xyz,scale):
    tree,buf=read_glb(folder/"body.glb")
    part=[]
    points=[]
    for mesh in tree["meshes"]:
        p=mesh["primitives"][0]
        count=len(accessor(tree,buf,p["attributes"]["POSITION"]))
        start=len(part)
        # UV splits must not count twice. Preserve the part ID.
        _,unique=np.unique(xyz[start:start+count],axis=0,return_index=True)
        points.extend((start+unique).tolist())
        part.extend([mesh["name"]]*count)
    if len(part)!=len(xyz):raise ValueError("Part count mismatch")
    ids=np.asarray(points)
    return ids,np.asarray(part)[ids],xyz[ids]/scale


def distances(entry,ids):
    record,(v,_,_,_,tracks),images,basis,offset=entry
    for action in ACTIONS:
        _,t,r=tracks[NAMES[action]]
        v0=(v[ids][None]@r[:-1].transpose(0,2,1)+t[:-1,None])/record["scale"]
        buf=np.empty((32,len(v0),len(ids)),np.uint8)
        for d in range(32):
            # A common registered 3D trajectory projects into every camera.
            q=(v0@basis[d,:2].T-offset[d]).astype(int)
            src=images[action][d,:len(v0),:,:,3]>127
            if (q<0).any() or q.max()>=src.shape[1]:raise ValueError("Clipping")
            safe=ndi.maximum_filter(src,size=(1,5,5))
            buf[d]=~safe[np.arange(len(v0))[:,None],q[:,:,1],q[:,:,0]]
        yield buf


def marks(evidence,cutoff=.5):
    """Count cameras seeing a persistent contradiction, separately for each action."""
    return np.stack([(m.mean(1)>=cutoff) for m in evidence])


def review(source,output,name):
    folder=output_folder(source,name)
    dest=output_folder(output,name)
    entry=inputs(folder)
    rec,(v,*_),_,_,_=entry
    ids,part,points=landmarks(folder,v,rec["scale"])
    evidence=list(distances(entry,ids))
    if [m.shape[1] for m in evidence]!=[45,45,45,9]:raise ValueError("Check accepted phases")
    counts=marks(evidence)
    held=np.arange(32)%4==2
    votes=counts[:,~held].sum(1)
    # A vertex can be hidden behind another object. Only true background is negative evidence.
    walk=votes[0]>=3
    repeated=walk&((votes[1]>=3)|(votes[2]>=3))
    strict=walk&(votes[1]>=3)&(votes[2]>=3)&(votes[3]>=3)
    target=counts[0,held].any(0)
    def score(sel):
        return [int(sel.sum()),int((sel&target).sum())]
    parts={}
    for key in np.unique(part):
        group=part==key
        parts[str(key)]=dict(total=int(group.sum()),walk=score(walk&group),
                             repeated=score(repeated&group),all=score(strict&group))
    report=dict(name=name,source=sha(folder/"body.glb"),points=len(points),walk=score(walk),
                repeated=score(repeated),all=score(strict),target=int(target.sum()),parts=parts)
    dest.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(dest/"evidence.npz",indices=ids,roles=part,xyz=points,**dict(zip(ACTIONS,evidence)))
    data=StringIO()
    table=csv.writer(data,delimiter=";")
    table.writerow(["part","index","x","y","z",*ACTIONS,"held_walk","repeated","all"])
    for i in np.argsort(-votes.sum(0).astype(float)):
        table.writerow([part[i],int(ids[i]),*points[i].round(5),*votes[:,i],
                        int(counts[0,held,i].sum()),int(repeated[i]),int(strict[i])])
    (dest/"vertices.csv").write_bytes(data.getvalue().encode("utf-8-sig"))
    report.update(samples=sha(dest/"evidence.npz"),rows=sha(dest/"vertices.csv"))
    save(dest/"evidence.json",report)
    print(report,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("output")
    args=parser.parse_args()
    throttle(2)
    for name in UNITS:review(args.source,args.output,name)