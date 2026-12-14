"""Audit wheel motion, spoke openings and component contacts in the reloaded GLB."""
import json
import numpy as np


def connected(welded):
    labels=np.arange(int(welded.max())+1)
    while True:
        copy=labels.copy()
        lowest=labels[welded].min(1)
        for column in welded.T:np.minimum.at(labels,column,lowest)
        labels=labels[labels]
        if np.array_equal(labels,copy):break
    return labels[welded[:,0]]


def fit_rotation(reference,current):
    u,_,v=np.linalg.svd(reference.T@current)
    matrix=u@v
    if np.linalg.det(matrix)<0:raise ValueError("Wheel reflection")
    return matrix,float(np.linalg.norm(reference@matrix-current,axis=1).max())


def rolling_motion(poses):
    """The closing sample after the last key is part of the angular distance."""
    change=poses[1:]@poses[:-1].transpose(0,2,1)
    skew=change-change.transpose(0,2,1)
    vector=skew[:,[2,0,1],[1,2,0]]*.5
    axis=vector.mean(0)
    axis=axis/max(np.linalg.norm(axis),1.e-10)
    step=np.arctan2(vector@axis,(np.trace(change,axis1=1,axis2=2)-1.)*.5)
    return dict(turns=float(step.sum()/(2*np.pi)),max_step_error_deg=float(
                np.degrees(np.abs(step-2*np.pi/len(step))).max()),axis=axis.tolist())


def count_openings(faces):
    ed=np.stack([faces,faces[:,[1,2,0]]],axis=-1).reshape(-1,2)
    edges,counts=np.unique(np.sort(ed,axis=1),axis=0,return_counts=True)
    if not (counts==2).all():raise ValueError("Open wheel")
    chi=len(np.unique(faces))-len(edges)+len(faces)
    if chi%2:raise ValueError("Nonorientable wheel")
    return 1-chi//2


class Rolling:
    def __init__(self,folder,mesh,faces,welded):
        info=json.loads((folder/"axle.json").read_bytes())
        self.scale=info["meters_per_pixel"]
        self.frames=[]
        self.dist=[]
        self.gaps=[]
        self.openings=[]
        self.indices=[]
        labels=connected(welded)
        ids,counts=np.unique(labels,return_counts=True)
        self.group=np.zeros(len(faces),int)
        for side,joint in enumerate(["Wheel.R","Wheel.L"],1):
            values=np.zeros(len(mesh.data.vertices))
            index=mesh.vertex_groups[joint].index
            for vertex in mesh.data.vertices:
                for link in vertex.groups:
                    if link.group==index:values[vertex.index]=link.weight
            active=values[faces]>.9999
            if (active.any(1)!=active.all(1)).any():raise ValueError("Partial wheel binding")
            sel=active.all(1)
            lab,cnt=np.unique(labels[sel],return_counts=True)
            main=labels==lab[cnt.argmax()]
            if not sel[main].all():raise ValueError("Mixed weights on rim")
            self.openings.append(count_openings(welded[main]))
            if self.openings[-1]!=info["spokes"]:raise ValueError("Spoke count changed")
            self.indices.append(np.unique(faces[sel]))
            self.group[sel]=side
        self.horses=[]
        for j,size in enumerate(info["horse_vertices"]):
            lab=ids[[len(np.unique(welded[labels==key]))==size for key in ids]]
            if len(lab)!=1:raise ValueError("Ambiguous horse label")
            mask=labels==lab[0]
            self.horses.append(np.unique(faces[mask]))
            self.group[mask]=3+j
        if self.horses and len(self.horses)!=2:raise ValueError("Expected double team")
        self.pairs=[]

    def sample(self,xyz):
        parts=[]
        for idx in self.indices:
            data=xyz[idx].astype(float)/self.scale
            parts.append(data-data.mean(0))
        if not self.frames:self.ref=parts
        fit=[fit_rotation(a,b) for a,b in zip(self.ref,parts)]
        self.frames.append([p[0] for p in fit])
        self.dist.append(max(p[1] for p in fit))
        if self.horses:
            a,b=self.horses
            self.gaps.append(float((xyz[b,0].min()-xyz[a,0].max())/self.scale))

    def collisions(self,a,b):
        x,y=np.sort(np.stack([self.group[a],self.group[b]],axis=1),axis=1).T
        wheel=((x==1)|(x==2)|(y==1)|(y==2))
        codes=np.select([wheel&(x==y),wheel&(y>=3),wheel,(x==3)&(y==4),
                         (x==0)&(y>=3),x>=3],[1,2,3,4,5,6],default=0)
        self.pairs.append(np.bincount(codes,minlength=7).tolist())

    def result(self):
        angles=[rolling_motion(poses) for poses in np.array(self.frames).transpose(1,0,2,3)]
        dot=float(np.dot(angles[0]["axis"],angles[1]["axis"]))
        return dict(openings=self.openings,rotation=angles,axis_dot=dot,
                    rigid_error_px=max(self.dist),min_gap_px=min(self.gaps) if self.gaps else None,
                    columns=["body","within_wheel","wheel_horse","wheel_other","between_horses",
                             "horse_cart","within_horse"],pairs=self.pairs,
                    max_pairs=np.max(self.pairs,0).tolist(),total_pairs=np.sum(self.pairs,0).tolist())