"""Blender-only measurement of the four closed wheel shells on the imported rig."""
import json
import numpy as np
from refine_rolling_audit import connected,count_openings,fit_rotation,rolling_motion


class Drums:
    def __init__(self,src,mesh,faces,welded):
        info=json.loads((src/"drums.json").read_bytes())
        self.scale=info["meters_per_pixel"]
        self.indices=[]
        self.frames=[]
        self.dist=[]
        self.openings=[]
        labels=connected(welded)
        used=set()
        if info["joints"]!=[f"Wheel.Drum.{i+1}" for i in range(4)]:
            raise ValueError("Missing drive joints")
        for joint in info["joints"]:
            weights=np.zeros(len(mesh.data.vertices))
            idx=mesh.vertex_groups[joint].index
            for vertex in mesh.data.vertices:
                for link in vertex.groups:
                    if link.group==idx:weights[vertex.index]=link.weight
            active=weights[faces]>.99999
            if (active.any(1)!=active.all(1)).any():raise ValueError("Incomplete wheel weights")
            take=active.all(1)
            label,=np.unique(labels[take])
            if not np.array_equal(take,labels==label) or label in used:raise ValueError("Coupled shells")
            used.add(label)
            holes=count_openings(welded[take])
            if holes:raise ValueError("Openings in solid wheel")
            self.openings.append(holes)
            self.indices.append(np.unique(faces[take]))

    def sample(self,xyz):
        parts=[]
        for ids in self.indices:
            data=xyz[ids].astype(float)/self.scale
            parts.append(data-data.mean(0))
        if not self.frames:self.ref=parts
        fit=[fit_rotation(a,b) for a,b in zip(self.ref,parts)]
        self.frames.append([p[0].T for p in fit])
        self.dist.append(max(p[1] for p in fit))

    def result(self):
        angles=[rolling_motion(poses) for poses in np.array(self.frames).transpose(1,0,2,3)]
        return dict(openings=self.openings,frames=len(self.frames),rotation=angles,
                    rigid_error_px=max(self.dist))