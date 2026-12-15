"""Blender measurements on the animated GLB, independent of the fitting rays."""
import json
import numpy as np


def audit_rows(rows):
    centers=rows.mean(2)
    span=centers[:,-1]-centers[:,0]
    length=np.linalg.norm(span,axis=1)
    if np.min(length)<1.e-6:raise ValueError("Missing oar")
    axis=span/length[:,None]
    steps=np.einsum("ni,nki->nk",axis,np.diff(centers,axis=1))
    # A straight shaft has collinear cross-section centres at every sample.
    err=np.linalg.norm(np.cross(axis[:,None],centers-centers[:,:1]),axis=2)
    section=rows-centers[:,:,None]
    plane=np.abs(np.einsum("ni,nkji->nkj",axis,section))
    return float(err.max()),float(steps.min()),float(plane.max())


class Rowing:
    def __init__(self,src,rest,faces,topo):
        from mathutils.kdtree import KDTree
        info=json.loads((src/"oars.json").read_bytes())
        self.scale=info["meters_per_pixel"]
        self.count=info["hull_vertices"]
        if topo["component_vertices"]!=[self.count]+[140]*30:
            raise ValueError("Expected one hull and 30 separate oars")
        with np.load(src/"surface.npz") as f:reference=f["v"]
        tree=KDTree(len(rest))
        for i,v in enumerate(rest):tree.insert(v,i)
        tree.balance()
        points=[]
        for v in reference[self.count:]*self.scale:
            _,i,gap=tree.find(v)
            if gap>.0004*self.scale:raise ValueError("Cannot map oar after import")
            points.append(i)
        if len(set(points))!=4200:raise ValueError("Oar vertices were lost on import")
        self.ids=np.array(points).reshape(30,14,10)
        # Separate the hull by connected component, including all UV splits.
        from refine_rolling_audit import connected
        _,inv=np.unique(rest.round(6),axis=0,return_inverse=True)
        group=connected(inv[faces])
        labels,counts=np.unique(group,return_counts=True)
        vessel=labels[counts.argmax()]
        self.hull=faces[group==vessel]
        if np.intersect1d(self.hull,self.ids).size:raise ValueError("Oar joined to the hull")
        self.probes=[]
        self.gaps=[]

    def sample(self,p):
        from mathutils.bvhtree import BVHTree
        self.probes.append(audit_rows(p[self.ids]/self.scale))
        tree=BVHTree.FromPolygons(p,self.hull,all_triangles=True)
        distances=[min(tree.find_nearest(v)[3] for v in ring)/self.scale for ring in p[self.ids[:,0]]]
        self.gaps.append(distances)

    def result(self):
        line,step,plane=np.array(self.probes).T
        gap=np.array(self.gaps)
        if not np.isfinite(gap).all() or not np.isfinite(self.probes).all():
            raise ValueError("Non-finite measurement")
        return dict(samples=len(gap),oars=gap.shape[1],measurements=int(gap.size),
                    line_error_px=float(line.max()),step_min_px=float(step.min()),
                    plane_error_px=float(plane.max()),gap_max_px=float(gap.max()),
                    gap_median_px=float(np.median(gap)),gap_p95_px=float(np.percentile(gap,95)),
                    gap_argmax=[int(i) for i in np.unravel_index(gap.argmax(),gap.shape)])