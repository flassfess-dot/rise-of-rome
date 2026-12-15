"""Collapse isolated short edges between adjacent vertices of a closed skin."""
from dataclasses import replace
import numpy as np
import trimesh


def contract(mesh,skin,shape,edges):
    if not 1<=len(edges)<=4:raise ValueError("Expected at most four local replacements")
    v=np.asarray(mesh.vertices)
    f=np.asarray(mesh.faces)
    keep=np.ones(len(v),bool)
    mapping=np.arange(len(v))
    records=[]
    used=set()
    for a,b in edges:
        if (min(a,b)<0 or max(a,b)>=len(v) or a==b or {a,b}&used
                or b not in mesh.vertex_neighbors[a]
                or len(set(mesh.vertex_neighbors[a])&set(mesh.vertex_neighbors[b]))!=2):
            raise ValueError("Invalid collapse link")
        used.update((a,b))
        length=float(np.linalg.norm(v[a]-v[b]))
        if length>2.:raise ValueError("Not a local edge")
        mapping[a]=b
        keep[a]=False
        records.append(dict(source=int(a),target=int(b),length=length))
    changed=mapping[f]
    valid=(changed!=np.roll(changed,1,1)).all(1)
    if (~valid).sum()!=len(edges)*2:raise ValueError("Unexpected deletion")
    ids=(keep.cumsum()-1)[mapping]
    out=trimesh.Trimesh(v[keep],ids[f[valid]],process=False)
    if not (out.is_volume and out.euler_number==mesh.euler_number and out.body_count==mesh.body_count
            and out.unique_faces().all() and out.nondegenerate_faces().all()):
        raise ValueError("Topology or winding changed")
    cosine=float((out.face_normals*mesh.face_normals[valid]).sum(1).min())
    if not cosine>=.9:raise ValueError("New triangle normal changed excessively")
    rig=replace(skin,weights=skin.weights[keep],ids=skin.ids[keep])
    info=dict(edges=records,normal_min=cosine,vertices_before=len(v),vertices_after=int(keep.sum()),
              faces_before=len(f),faces_after=len(out.faces),components=out.body_count,euler=int(out.euler_number))
    return out,rig,shape[:,keep],info,ids


def chart(mesh,mapping,out,old,faces,uv,turns):
    """Reuse each surviving triangle's UV corners even across different material islands."""
    from scipy.spatial import cKDTree
    from refine_relax import turn_uv
    distance,weld=cKDTree(mesh.vertices).query(old)
    if distance.max()>.0004 or len(np.unique(weld))!=len(mapping):
        raise ValueError("Source seam mismatch")
    if turns:faces=turn_uv(faces,uv,weld,turns)
    target=mapping[weld]
    revised=target[faces]
    good=(revised!=np.roll(revised,1,1)).all(1)
    used,indices=np.unique(faces[good],return_inverse=True)
    full=target[used]
    f=indices.reshape(-1,3)
    def ordered(tri):
        rot=tri.argmin(1)[:,None]+np.arange(3)
        rows=np.take_along_axis(tri,rot%3,axis=1)
        return rows[np.lexsort(rows.T)]
    if (len(np.unique(full))!=len(out.vertices)
            or not np.array_equal(ordered(out.faces),ordered(full[f]))
            or not np.array_equal(uv[used][f],uv[faces[good]])):
        raise ValueError("Rebuilt triangles diverged")
    return full,f,uv[used]