"""Blender-only component checks for the hand-carried basket."""
import json
import numpy as np


SUPPORTED=("villager_forager","villager_forager_carry","villager_farmer_carry")


def item_faces(welded,count):
    # All UV copies of a geometric vertex have already been merged for this
    # connectivity test. Do not rely on GLB vertex order after import.
    parent=np.arange(int(welded.max())+1)
    while True:
        before=parent.copy()
        lowest=parent[welded].min(1)
        for column in welded.T:
            np.minimum.at(parent,column,lowest)
        parent=parent[parent]
        if np.array_equal(parent,before):break
    ids,counts=np.unique(parent,return_counts=True)
    label=ids[counts==count]
    if len(label)!=1:raise ValueError("Rigid component is ambiguous")
    return parent[welded[:,0]]==label[0]


def cap_indices(xyz,length):
    """The two extreme rings on the principal axis, independent of UV seam duplicates."""
    _,idx=np.unique(xyz.round(6),axis=0,return_index=True)
    data=xyz[idx]
    data=data-data.mean(0)
    axis=np.linalg.eigh(data.T@data)[1][:,-1]
    projection=data@axis
    tol=max(2e-6,length*1e-5)
    if abs(np.ptp(projection)-length)>tol:raise ValueError("Unexpected feature length")
    return (idx[projection-projection.min()<=tol],idx[projection.max()-projection<=tol])


class Carried:
    def __init__(self,folder,mesh,faces,welded,feature=False):
        self.feature=feature
        meta=json.loads((folder/('feature.json' if feature else 'basket.json')).read_bytes())
        self.face=item_faces(welded,meta['vertices' if feature else 'basket_vertices'])
        self.indices=np.unique(faces[self.face])
        def weights(name):
            group=mesh.vertex_groups[name]
            values=np.zeros(len(mesh.data.vertices))
            for vertex in mesh.data.vertices:
                for info in vertex.groups:
                    if info.group==group.index:values[vertex.index]=info.weight
            return values
        values=weights(meta["joint"])
        if not (values[self.indices]>.9999).all():raise ValueError("Inconsistent rigid weights")
        if "grip_joint" in meta:
            values=weights(meta["grip_joint"])
            if (values[self.indices]>.0001).any():raise ValueError("Rigid component shares grip vertices")
        values[self.indices]=0.
        self.palm=np.flatnonzero(values>.975)
        self.counts=[]
        self.dist=[]
        self.error=[]
        self.ends=[]
        if feature:
            self.length=meta["length"]
            self.body_faces=faces[~self.face]
        self.scale=meta["meters_per_pixel"]

    def sample(self,xyz,faces,a,b):
        codes=self.face[a].astype(int)+self.face[b].astype(int)
        self.counts.append(np.bincount(codes,minlength=3).tolist())
        body=xyz[self.indices].astype(float)
        centered=body-body.mean(0)
        if not self.error:self.rest=centered
        u,s,vh=np.linalg.svd(self.rest.T@centered)
        rot=u@vh
        if np.linalg.det(rot)<0:raise ValueError("Unexpected reflection")
        self.error.append(float(np.linalg.norm(self.rest@rot-centered,axis=1).max()/self.scale))
        if self.feature:
            from mathutils.bvhtree import BVHTree
            tree=BVHTree.FromPolygons(xyz,self.body_faces,all_triangles=True)
            indices=cap_indices(body,self.length*self.scale)
            self.ends.append([min(tree.find_nearest(tuple(v))[3] for v in body[ids])/self.scale
                              for ids in indices])
        if len(self.palm) and not self.feature:
            from mathutils.bvhtree import BVHTree
            tree=BVHTree.FromPolygons(xyz,faces[self.face],all_triangles=True)
            self.dist.append(float(min(tree.find_nearest(tuple(xyz[i]))[3] for i in self.palm)/self.scale))

    def result(self):
        if self.feature:
            return dict(pairs=self.counts,cap_distances_px=self.ends,cap_gap_px=float(np.max(self.ends)),
                        columns=["body","between","line"],
                        max_pairs=np.max(self.counts,axis=0).tolist(),rigid_error_px=max(self.error))
        return dict(body_basket_pairs=self.counts,columns=["body","between","basket"],
                    max_pairs=np.max(self.counts,axis=0).tolist(),
                    rigid_error_px=max(self.error),palm_min_px=self.dist,
                    grip_worst_px=max(self.dist) if self.dist else None)