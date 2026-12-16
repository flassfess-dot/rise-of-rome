"""Evaluate the independent imports and count only horse rays visible through the carriage."""
import argparse
import numpy as np
from scipy.spatial import cKDTree

from night_hull import native,render
from night_worker import save,sha,throttle
from refine_action_bundle import checked
from refine_actor_roles import actors,ownership
from refine_detach_review import surface
from refine_export import metrics
from refine_silhouette_fit import read
from refine_silhouette_publish import evaluate
from refine_source import ROOT,ASSETS,output_folder,discover,PixelCentre
from refine_waist_sources import cameras
from rig_gltf import read_mesh,read_glb
from io import BytesIO
from PIL import Image
from refine_cart_publish import span


class Stage:
    def __init__(self,src,model):
        rec=checked(model,"actors.json")
        if rec["source"]!=sha(src/"result.json"):raise ValueError("Check rig")
        tags=np.load(src/"standing.npz")["roles"]
        with np.load(src/"correction.npz") as p:
            tree=cKDTree(p["base"]*float(p["scale"]))
        self.positions=np.load(model/"blender.npy")
        self.lib=native(ROOT)
        self.seq=PixelCentre(discover(ASSETS)[src.name])
        self.actors={}
        self.names=actors(src.name)
        owners=ownership(tags,src.name)
        masks=tuple(owners==name for name in self.names)
        if not np.all(np.sum(masks,0)==1):raise ValueError("Incomplete partition")
        first=0
        all_ids=[]
        all_uv=[]
        all_faces=[]
        parts=[]
        for i,(name,mask) in enumerate(zip(self.names,masks,strict=True)):
            ids,tri,uv,image,_=surface(model/(name+".glb"),tree,mask)
            self.actors[name]=(ids,tri,uv,image)
            n=len(image)
            if not i:self.atlas=np.zeros((n*2,n*2,3),np.uint8)
            x,y=i%2*n,i//2*n
            self.atlas[y:y+n,x:x+n]=image
            all_ids.append(ids)
            all_uv.append((uv*(n-1)+[x,y])/(2*n-1))
            all_faces.append(tri+first)
            first+=len(ids)
            parts.extend([1<<i]*len(tri))
        self.occupied=self.coupled=self.atlas
        self.plate=self.shade=None
        if rec.get("contact"):
            scene,raw=read_glb(model/"assembly.glb")
            def texture(owner):
                mat,=[p for p in scene["materials"] if p["name"].startswith(owner+".")]
                slot=mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]
                view=scene["images"][scene["textures"][slot]["source"]]["bufferView"]
                a,b=span(scene,view)
                return np.asarray(Image.open(BytesIO(raw[a:b])))
            self.plate=texture("chariot")
            self.occupied=self.atlas.copy()
            self.occupied[:n,n:]=self.plate
            if rec.get("flank"):
                self.shade=texture("horse")
                self.coupled=self.atlas.copy()
                self.coupled[:n,:n]=self.occupied[:n,:n]=self.shade
        self.uv=np.ascontiguousarray(np.vstack(all_uv),np.float32)
        self.ids=np.concatenate(all_ids)
        parts=np.asarray(parts)
        tri=np.ascontiguousarray(np.vstack(all_faces),np.int32)
        self.tri={k:tri[(parts&k)>0] for k in range(1,8)}

    def projected(self,d):
        o=self.seq.orbit
        q=self.positions@o.basis(d,30).T
        q[:,:,:2]+=o.anchor
        return q

    def draw(self,q,k=7,size=None):
        if size is None:size=self.seq.orbit.canvas_size
        if k in (1,2,4):
            ids,f,uv,image=self.actors[self.names[k.bit_length()-1]]
            return render(self.lib,q[ids],f,uv,image,size)
        maps=self.occupied if k in (6,7) else self.coupled if k==3 else self.atlas
        return render(self.lib,q[self.ids],self.tri[k],self.uv,maps,size)


def through(stage,prior):
    cam,_=cameras(stage.seq)
    d=24
    ids=np.load(prior/"groups.npz")["weld"]
    tags=np.load(prior/"standing.npz")["roles"][ids]
    pts=np.load(prior/"correction.npz")["points"][:,ids]
    _,_,f,uv,image=read_mesh(prior/"walk.glb")
    def old(q,k):
        part=np.where(tags=="Horse",1,np.where(tags=="Driver",4,2))
        return render(stage.lib,q,np.ascontiguousarray(f[part[f[:,0]]&k>0],np.int32),uv,image,160)
    counts=[]
    _,offset=cameras(stage.seq)
    x,y=np.int32(np.array(stage.seq.orbit.anchor)+.5)+offset[d]
    for t in range(45):
        ref=np.asarray(stage.seq.frame(d,t))[y:y+160,x:x+160,3]>127
        row=[]
        for pose,draw in [(pts[t],old),(stage.positions[t],lambda q,k:stage.draw(q,k,160))]:
            q=pose@cam[d,:,:3].T+cam[d,:,3]
            actor=draw(q,1)[:,:,3]>127
            other=draw(q,6)[:,:,3]>127
            p=np.s_[48:80,27:124]
            # Require absence of both the box and driver along the entire ray.
            # A painted surface cannot pass this test.
            valid=(actor&~other&ref)[p]
            empty=~(actor|other)[p]
            bg=~ref[p]
            row.append([int(valid.sum()),int((empty^bg).sum()),int((empty&bg).sum()),int((empty|bg).sum())])
        counts.append(row)
    data=np.array(counts)
    report=[]
    for i in range(2):
        hit,err,common,union=data[:,i].T
        report.append(dict(minimum=int(hit.min()),maximum=int(hit.max()),mean=float(hit.mean()),
                   gap_error=float(err.mean()),gap_iou=float(common.sum()/union.sum())))
    return dict(pixels=counts,before=report[0],after=report[1])


def audit(src,model,dest):
    rec=checked(model,"actors.json")
    prior=output_folder(rec["parent"],src.name)
    stage=Stage(src,model)
    proof=through(stage,prior)
    print("rear",proof["before"],proof["after"],flush=True)
    if not proof["after"]["minimum"]:raise ValueError("Occluded rump")
    data=np.asarray(read(src/"scores.json")["values"])
    for d in range(32):
        for t,q in enumerate(stage.projected(d)):
            ref=stage.seq.frame(d,t)
            observed=metrics(ref,stage.draw(q))
            if abs(observed[0]-data[d,t,1,0])>.0006:raise ValueError("Incorrect silhouette")
            data[d,t,1]=observed
        if d%8==7:print("audited",d+1,flush=True)
    stats=evaluate(data)
    print(stats,flush=True)
    dest.mkdir(exist_ok=False,parents=True)
    save(dest/"scores.json",dict(values=data.tolist()))
    save(dest/"visibility.json",proof)
    save(dest/"audit.json",dict(source=sha(model/"actors.json"),summary=stats,
         rear=dict(before=proof["before"],after=proof["after"]),files={p.name:sha(p) for p in dest.iterdir()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("src","model","dest"):parser.add_argument(arg)
    args=parser.parse_args()
    throttle(2)
    audit(*(output_folder(path,"chariot_archer") for path in (args.src,args.model,args.dest)))