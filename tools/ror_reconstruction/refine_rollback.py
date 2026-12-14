"""Protect the clean input motion near newly intersecting triangles on a refined skin."""
from dataclasses import replace
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from refine_contours import Kernels, gpu
from refine_subframe import subposes
from refine_contact import detect


def blend_local(skin,baseline,mix):
    """Shortest arc for the changed joint keys, preserving all other world transforms."""
    delta=skin.world.transpose(0,1,3,2)@baseline.world
    axis=Rotation.from_matrix(delta.reshape(-1,3,3)).as_rotvec()*mix.reshape(-1,1)
    world=skin.world@Rotation.from_rotvec(axis).as_matrix().reshape(delta.shape)
    pos=skin.pos+(baseline.pos-skin.pos)*mix[:,:,None]
    return replace(skin,pos=pos,world=world)


def neighborhood(faces,affected):
    weight=affected.astype(float)
    for blend in (1.,.75,.45,.20,.05):
        ring=np.unique(faces[affected[faces].any(axis=1)])
        weight[ring]=np.maximum(weight[ring],blend)
        affected=weight>0
    return weight[:,None]


def recover(mesh,skin,reference,baseline,tick,limit=5):
    """Roll back only a local change, then verify every sample, including the loop."""
    if not (np.array_equal(mesh.faces,reference.faces) and np.array_equal(skin.ids,baseline.ids)
            and skin.names==baseline.names and skin.parents==baseline.parents
            and np.array_equal(skin.joints,baseline.joints)):
        raise ValueError("Reference must have the same topology and skeleton")
    if any(not name.startswith("Surface.") for name in skin.names[1:]):
        raise ValueError("Joint rollback requires independent surface controls")
    k=Kernels()
    ids=gpu(skin.ids,torch.long)
    faces=gpu(mesh.faces,torch.int32)
    @torch.no_grad()
    def collisions(verts,rig):
        r,p=subposes(rig)
        M=gpu(r)
        t=gpu(p)
        w=gpu(rig.weights)
        local=gpu(verts)[:,None]-gpu(rig.joints)[ids]
        xyz=torch.zeros((len(M),len(ids),3),device="cuda")
        for a in range(0,len(M),16):
            for i in range(4):
                point=(M[a:a+16,ids[:,i]]@local[None,:,i,:,None])[...,0]+t[a:a+16,ids[:,i]]
                xyz[a:a+16]+=point*w[None,:,i,None]
        return detect(k,xyz,faces).cpu().numpy()
    hot=collisions(mesh.vertices,skin)
    tick(("initial",len(hot)))
    if not len(hot):return mesh,skin
    if len(collisions(reference.vertices,baseline)):
        # The old GLB is clean, but weights projected onto a new midpoint
        # can still cause subpixel crossings. Use a corrected reference
        # only if the independent collision check accepts the entire loop.
        from refine_subframe import repair
        reference,_=repair(reference,baseline,tick,iterations=110)
        if len(collisions(reference.vertices,baseline)):
            raise ValueError("Refusing to use a self-intersecting reference")
    mix=np.zeros(skin.pos.shape[:2])
    affected=np.zeros(len(mesh.vertices),bool)
    for loop in range(limit):
        for frame in np.unique(hot[:,0]):
            vertices=np.unique(mesh.faces[hot[hot[:,0]==frame,1:]])
            links=np.unique(skin.ids[vertices][(skin.weights[vertices]+baseline.weights[vertices])>.001])
            # The interpolated world transform also depends on every joint
            # above a contributing one, even if its direct weight is zero.
            while True:
                above=np.asarray(skin.parents)[links[links!=0]]
                expanded=np.union1d(links,above)
                if len(expanded)==len(links):break
                links=expanded
            if loop>=2:links=np.arange(len(skin.names))
            affected[vertices]=True
            for shift,amount in [(-1,.35),(0,1.),(1,1.),(2,.35)]:
                idx=(int(frame)//4+shift)%len(mix)
                mix[idx,links]=np.maximum(mix[idx,links],amount)
        if loop>0:
            affected[np.unique(mesh.faces[affected[mesh.faces].any(1)])]=True
        spatial=neighborhood(mesh.faces,affected)
        best=None
        for strength in ((.5,1.) if loop==0 else (1.,)):
            pose=blend_local(skin,baseline,mix*strength)
            for patch in (False,True):
                trial=mesh.copy()
                rig=pose
                if patch:
                    alpha=spatial*strength
                    trial.vertices=mesh.vertices+(reference.vertices-mesh.vertices)*alpha
                    rig=replace(pose,weights=skin.weights+(baseline.weights-skin.weights)*alpha)
                    if not trial.is_volume or (trial.face_normals*mesh.face_normals).sum(1).min()<.15:continue
                pending=collisions(trial.vertices,rig)
                tick(("local",loop,strength,patch,int(np.count_nonzero(mix)),int(affected.sum()),len(pending)))
                if not len(pending):
                    return trial,rig
                if best is None or len(pending)<len(best):
                    best=pending
        hot=best
    raise RuntimeError("The local correction could not preserve the clean cycle")


def restore(name,parent,version,split):
    import json
    from refine_source import output_folder
    from refine_shape import prepare
    from refine_polish import load_surface,validate_parent
    from refine_split import refine
    from refine_fit import Skin
    from refine_export import export
    from night_worker import save,sha
    def tick(item):print(name,item,flush=True)
    src=output_folder(parent,name)
    dest=output_folder(version,name)
    if src==dest or (dest/"report.json").is_file():raise FileExistsError(dest)
    unit,seq,lib,clouds,_,ang,step,prev=prepare(name,tick,True)
    rec=json.loads((src/"parent.json").read_bytes())
    original=output_folder(rec["version"],name)
    if dest==original:raise FileExistsError(dest)
    scale=seq.orbit.meters_per_pixel
    def read(path):
        report=json.loads((path/"report.json").read_bytes())
        if (json.loads(json.dumps(seq.manifest()))!=report["registration"] or ang!=report["angle"]
                or sha(path/"walk.glb")!=report["hashes"]["walk.glb"]):
            raise ValueError("Cached reference is outdated")
        m=load_surface(path,scale)
        rig=Skin.load(path/"skin.npz")
        validate_parent(path,m,rig,scale)
        return m,rig,report
    reference,baseline,meta=read(original)
    if meta["max_pairs"] or meta["hashes"]["walk.glb"]!=rec["hash"]:
        raise ValueError("A clean matching parent is required")
    if split!=rec.get("split",0):raise ValueError("Mismatch in subdivision budget")
    if split:reference,baseline=refine(reference,baseline,split,tick)
    m,skin,report=read(src)
    m,skin=recover(m,skin,reference,baseline,tick)
    dest.mkdir(exist_ok=True,parents=True)
    np.savez(dest/"surface.npz",v=m.vertices,f=m.faces)
    skin.save(dest/"skin.npz")
    save(dest/"parent.json",dict(version=parent,hash=report["hashes"]["walk.glb"],fallback=rec))
    export(unit,seq,lib,ang,report["bind"],m,skin,prev,dest,tick)


if __name__=="__main__":
    import os,argparse
    from night_worker import throttle
    device=os.environ.get("CUDA_VISIBLE_DEVICES")
    throttle(2)
    if device is None:os.environ.pop("CUDA_VISIBLE_DEVICES",None)
    else:os.environ["CUDA_VISIBLE_DEVICES"]=device
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--version",required=True)
    parser.add_argument("--parent",required=True)
    parser.add_argument("--split",type=int,default=0)
    args=parser.parse_args()
    restore(args.name,args.parent,args.version,args.split)