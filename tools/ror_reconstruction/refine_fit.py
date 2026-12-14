"""Fixed-topology rig with explicit leg chains and regularized surface controls."""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from night_fit import controls, track, bones
from refine_legs import leg_tracks, bind_legs, leg_transforms, skin_points
from rig_gltf import read_mesh, write_rig
from audit_export import normalize


@dataclass
class Skin:
    names: list
    parents: list
    joints: np.ndarray
    tips: np.ndarray
    ids: np.ndarray
    weights: np.ndarray
    world: np.ndarray
    pos: np.ndarray

    def points(self,v):
        return skin_points(v,self.ids,self.weights,self.joints,self.world,self.pos)

    def save(self,path):
        np.savez(path,**vars(self))

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as pack:
            fields=dict(pack)
        for k in ("names","parents"):
            fields[k]=fields[k].tolist()
        return cls(**fields)

    def export(self,v,folder,unit,scale):
        vertices=read_mesh(folder/"model.glb")[0]
        dist,weld=cKDTree(v).query(vertices/scale)
        if dist.max()>.0002:
            raise ValueError(f"Bind vertices mismatch {dist.max()}")
        parent_inv=self.world[:,self.parents[1:]].transpose(0,1,3,2)
        local,rel=self.world.copy(),self.pos.copy()
        local[:,1:]=parent_inv@self.world[:,1:]
        rel[:,1:]=(parent_inv@(self.pos[:,1:]-self.pos[:,self.parents[1:]])[...,None])[...,0]
        write_rig(folder/"model.glb",folder/"staged.glb",self.names,self.parents,
                  self.joints*scale,self.tips*scale,self.ids[weld],self.weights[weld],
                  local,self.pos[:,0]*scale,unit.ms,label=unit.name,translations=rel*scale)
        normalize(folder/"staged.glb",folder/"walk.glb")


def fit(unit,mesh,clouds,bind,tick,horse=False):
    v=np.asarray(mesh.vertices)
    f=np.asarray(mesh.faces)
    biped=unit.group in ("workers","foot")
    config={"animals":(170,2.1),"mounted":(190,2.2),"chariots":(202,3.8),
            "machines":(120,14.),"workers":(146,2.2),"foot":(146,2.2)}
    count,stiffness=config[unit.group]
    parents,joints,ids,weights,w,a,b=controls(v,f,count)
    guides=None
    if horse:
        from refine_horse import trajectories, horse_weights, transforms
        tracks=trajectories(clouds,unit.name)
        leg_ids,leg_weights,mix=horse_weights(v,f,tracks[bind])
        lj,lt,lr,lp=transforms(tracks,bind)
        exact=skin_points(v,leg_ids,leg_weights,lj,lr,lp)
        guides=(exact-v,mix[:,None])
    if biped:
        tracks=leg_tracks(clouds)
        leg_ids,leg_weights,mix=bind_legs(v,f,tracks[bind])
        lj,lt,lr,lp=leg_transforms(tracks,bind)
        exact=skin_points(v,leg_ids,leg_weights,lj,lr,lp)
        guides=(exact-v,mix[:,None])
    targets=[pts[np.linspace(0,len(pts)-1,min(len(pts),8500),dtype=int)] for pts in clouds]
    moves=track(v,w,a,b,targets,bind,stiffness,tick,guides)
    world,pos=bones(v,w,joints,moves)
    tips=joints.copy()
    tips[0,2]+=5
    tips[1:]+=.4*(joints[1:]-joints[parents[1:]])
    names=["Root"]+[f"Surface.{i:03d}" for i in range(1,len(joints))]
    if biped:
        for i,side in enumerate(("L","R")):
            j=count+i*3
            parents.extend([0,j,j+1])
            names.extend([f"{part}.{side}" for part in ("Thigh","Shin","Foot")])
    if horse:
        for i in range(tracks.shape[1]):
            side=("FL","HL","FR","HR")[i%4]
            if tracks.shape[1]>4:side=f"{1+i//4}.{side}"
            j=count+i*4
            parents.extend([0,j,j+1,j+2])
            names.extend([f"{part}.{side}" for part in ("Upper","Lower","Pastern","Hoof")])
    if biped or horse:
        combined=np.column_stack([weights*(1-mix[:,None]),leg_weights*mix[:,None]])
        selection=np.argsort(-combined,axis=1)[:,:4]
        weights=np.take_along_axis(combined,selection,axis=1)
        weights/=weights.sum(axis=1,keepdims=True)
        ids=np.take_along_axis(np.column_stack([ids,leg_ids+count]),selection,axis=1)
        joints=np.vstack([joints,lj])
        tips=np.vstack([tips,lt])
        world=np.concatenate([world,lr],axis=1)
        pos=np.concatenate([pos,lp],axis=1)
    return Skin(names,parents,joints,tips,ids,weights,world,pos)


def compare(lib,seq,mesh,xyz,angle,views=range(32)):
    from night_hull import render
    o=seq.orbit
    rgb=np.zeros((2,2,3), np.uint8)
    uv=np.zeros((len(mesh.vertices),2),np.float32)
    f=np.ascontiguousarray(mesh.faces,dtype=np.int32)
    rows=[]
    for d in views:
        for p,pts in enumerate(xyz):
            ref=np.asarray(seq.frame(d,p))[:,:,3]>127
            coords=pts@o.basis(d,angle).T
            coords[:,:2]+=o.anchor
            mod=render(lib,coords,f,uv,rgb,o.canvas_size)[:,:,3]>127
            lo,hi=np.where(ref)[0][[0,-1]]
            cut=round(lo+(hi-lo)*2/3)
            rows.append([d,p,(ref&mod).sum()/(ref|mod).sum(),
                         (ref[cut:]&mod[cut:]).sum()/max(1,(ref[cut:]|mod[cut:]).sum())])
    rows=np.asarray(rows)
    print("ALL, PROFILES, WORST",rows[:,2].mean(),
          rows[np.isin(rows[:,0],(0,16)),3].mean(),rows[rows[:,2].argmin()],flush=True)
    return rows


if __name__=="__main__":
    from night_worker import throttle
    from refine_shape import prepare,cached_surface,ROOT
    import sys,time
    throttle(2)
    for name in sys.argv[1:]:
        t=time.time()
        def tick(msg):
            print(name,round(time.time()-t,1),msg,flush=True)
        unit,seq,lib,clouds,bind,angle,step,prev=prepare(name,tick)
        m=cached_surface(lib,seq,bind,angle,step*.60)
        dest=ROOT/"rigs"
        dest.mkdir(exist_ok=True)
        result=fit(unit,m,clouds,bind,tick)
        result.save(dest/(name+".npz"))
        tick("Checking")
        compare(lib,seq,m,result.points(m.vertices),angle)
        del seq,clouds