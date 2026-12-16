"""Cross-check the separately switchable Blender objects and their standing clearance."""
from pathlib import Path
import json
import sys
import bpy
import numpy as np
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

sys.path.insert(0,str(Path(__file__).resolve().parent))
from render_cycle import coordinates,set_time
from audit_mesh import intersecting_pairs


def check(src,dest,ms):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.render.fps=1000
    scene.render.fps_base=1.
    bpy.ops.import_scene.gltf(filepath=str(dest/"assembly.glb"),bone_heuristic="BLENDER",disable_bone_shape=True)
    arm,=[o for o in scene.objects if o.type=="ARMATURE"]
    meshes={o.name:o for o in scene.objects if o.type=="MESH"}
    parts=json.loads((dest/"parts.json").read_bytes())["parts"]
    if set(meshes)!={r["name"] for r in parts}:raise ValueError(str(list(meshes)))
    with np.load(src/"correction.npz") as pack:
        scale=float(pack["scale"])
        v=pack["base"]*scale
        poses=pack["points"]*scale
    with np.load(src/"standing.npz") as pack:
        inside=pack["inside"]
        sole=pack["sole"]
        floor=pack["floor"]
    standing=json.loads((src/"standing.json").read_bytes())
    hitch=standing.get("hitch")
    braces=standing.get("braces")
    labels=np.load(dest/"groups.npz")["group"]
    nearest=KDTree(len(v))
    for i,pt in enumerate(v):nearest.insert(pt,i)
    nearest.balance()
    objects=[]
    faces=[]
    mapping=[]
    offset=0
    for j,item in enumerate(parts):
        obj=meshes[item["name"]]
        if (not obj.data.shape_keys or not any(m.type=="ARMATURE" and m.object==arm for m in obj.modifiers)
                or len(obj.data.polygons)!=item["faces"]):raise ValueError(obj.name)
        xy=coordinates(obj)
        ids=[nearest.find(p) for p in xy]
        if max(x[2] for x in ids)>.00001:raise ValueError("Rest mapping")
        lookup=np.array([i for _,i,_ in ids])
        if not (labels[lookup]==j).all():raise ValueError("Cross part binding")
        tri=np.array([tuple(t.vertices) for t in obj.data.polygons],dtype=np.int32)
        mapping.append(lookup)
        faces.append(tri+offset)
        objects.append(obj)
        offset+=len(lookup)
    lookup=np.concatenate(mapping)
    if len(np.unique(lookup))!=len(v):raise ValueError("Missing surface")
    merged=np.vstack(faces)
    welded=lookup[merged]
    graph=bpy.context.evaluated_depsgraph_get()
    front={"chariot_archer":31.,"chariot":50.,"scythed_chariot":52.}[src.name]
    belly=inside&(v[:,2]/scale>=116.)&(v[:,2]/scale<=145.)&(v[:,1]/scale<front)
    cabin=[f for f,part in zip(faces,parts) if part["name"] in ("Wooden frame","Painted box",
               "Wooden floor","Handrail","Trim","Supports","Front stays","Shafts","Chariot and horse")]
    cabin=np.vstack(cabin)
    floor_tris=merged[floor[welded].all(axis=1)]
    soles=np.flatnonzero(sole[lookup])
    if len(floor_tris)<10 or not len(soles):raise ValueError("Missing support plane")
    if "Painted box" in meshes:
        # Keep the hand on the rail and the held accessory out of the waist statistic.
        belly&=(np.abs(v[:,0]/scale)<17.)&(v[:,1]/scale>front-23.)&(v[:,2]/scale<140.)
    if np.count_nonzero(belly)<24:raise ValueError("Not enough waist samples")
    indices=np.flatnonzero(belly[lookup])
    output=[]
    _,select=np.unique(lookup,return_index=True)
    if hitch:
        names=[part["name"] for part in parts]
        caps=np.asarray(hitch["caps"],dtype=int)
        hitch_faces=faces[names.index(hitch["target"])]
        if (caps.shape!=(1 if src.name=="scythed_chariot" else 2,13)
                or np.any(labels[caps]!=names.index("Hitch"))):raise ValueError("Invalid hitch sockets")
    if braces:
        names=[part["name"] for part in parts]
        sockets=np.asarray(braces["caps"],dtype=int)
        if (sockets.shape!=(2,2,13) or np.any(labels[sockets]!=names.index("Front stays"))
                or len(np.unique(sockets))!=sockets.size):
            raise ValueError("Check stay ends")
        seat_faces=[faces[names.index(key)] for key in (braces.get("target","Horse"),"Handrail")]
    if "overhang" in standing:
        with np.load(src/"standing.npz") as pack:
            tags=pack["roles"]
        deck_mesh=faces[names.index("Wooden floor")]
        underside=v[tags=="Deck",2].min()/scale
        contact=np.flatnonzero((tags=="Frame")&(v[:,1]/scale>81.)&
                               (np.abs(v[:,2]/scale-underside+.15)<1.e-5))
        if contact.shape!=(4,) or not np.all(labels[contact]==names.index("Wooden frame")):
            raise ValueError("Rear timber seats")
    if "posts" in standing:
        from refine_posts import layout
        with np.load(src/"standing.npz") as pack:
            tags=pack["roles"]
        if not braces:raise ValueError("Check driver assembly")
        supports=faces[names.index("Supports")]
        timber=faces[names.index("Wooden frame")]
        feet=[]
        fittings=[]
        for _,_,post,trims,n in layout(v/scale,tags):
            feet.append(post)
            for trim in trims:
                fittings.append(np.r_[trim[:n],trim[-2]])
    for i in range(len(poses)+1):
        set_time(scene,i*ms)
        pts=np.vstack([coordinates(o.evaluated_get(graph)) for o in objects])
        target=poses[i%len(poses)]
        deviation=np.linalg.norm(pts-target[lookup],axis=1).max()/scale
        if deviation>=.008:raise ValueError(f"Different phase {i}: {deviation}")
        hits,_=intersecting_pairs(pts,merged,welded,1.e-6)
        cart=BVHTree.FromPolygons(pts,cabin,all_triangles=True)
        surface=BVHTree.FromPolygons(pts,floor_tris,all_triangles=True)
        error=max(surface.find_nearest(pts[k])[3] for k in soles)
        if error>.00202:raise ValueError(f"Sole extends past the real floor {error}")
        distances=[cart.find_nearest(pts[k])[3] for k in indices]
        p=pts[select]
        deck=p[floor]
        center=deck.mean(0)
        axis=np.linalg.svd(deck-center,full_matrices=False)[-1][-1]
        axis*=np.sign(axis[2])
        gap=(p[sole]-center)@axis
        output.append(dict(phase=i,max_error_px=float(deviation),crossings=len(hits),
                     gap_min_mm=float(gap.min()*1000),gap_max_mm=float(gap.max()*1000),
                     floor_distance_mm=float(error*1000),waist_vertices_min_mm=float(min(distances)*1000)))
        if hitch:
            # Distances in original sprite pixels from the imported end caps to the moving target.
            tree=BVHTree.FromPolygons(pts,hitch_faces,all_triangles=True)
            clearance=[min(tree.find_nearest(p[q])[3] for q in side)/scale for side in caps]
            if not 0.<min(clearance)<=max(clearance)<1.:raise ValueError(f"Open hitch at {i}: {clearance}")
            output[-1]["tip_distance_px"]=clearance
        if braces:
            ends=[]
            for j,tri in enumerate(seat_faces):
                tree=BVHTree.FromPolygons(pts,tri,all_triangles=True)
                for side in sockets[:,j]:
                    ends.append(min(tree.find_nearest(p[q])[3] for q in side)/scale)
            if not 0.<min(ends)<=max(ends)<1.:raise ValueError(f"Loose stay at {i}: {ends}")
            output[-1]["stay_distance_px"]=ends
        if "overhang" in standing:
            tree=BVHTree.FromPolygons(pts,deck_mesh,all_triangles=True)
            seat=[tree.find_nearest(p[q])[3]/scale for q in contact]
            if max(abs(x-.15) for x in seat)>.002:raise ValueError(f"Loose timber at {i}: {seat}")
            output[-1]["beam_distance_px"]=seat
        if "posts" in standing:
            distances=[]
            for tri,groups in [(supports,fittings),(timber,feet)]:
                tree=BVHTree.FromPolygons(pts,tri,all_triangles=True)
                distances.extend(min(tree.find_nearest(p[q])[3] for q in group)/scale for group in groups)
            if not 0.<min(distances)<=max(distances)<1.:
                raise ValueError(f"Open support at {i}: {distances}")
            output[-1]["post_distance_px"]=distances
    if any(s["crossings"] or not 1.94<s["gap_min_mm"]<=s["gap_max_mm"]<2.02 for s in output):
        raise ValueError(f"Assembly motion {output[:2]}")
    report=dict(joints=len(arm.data.bones),nodes=list(meshes),frames=len(poses),values=output,
        rest_vertices=len(v),waist_vertices=int(belly.sum()),floor=int(floor.sum()),sole=int(sole.sum()),
        low=min(r["gap_min_mm"] for r in output),high=max(r["gap_max_mm"] for r in output),
        minimum=min(r["waist_vertices_min_mm"] for r in output),max_error=max(r["max_error_px"] for r in output))
    (dest/"assembly.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("Assembly",{k:q for k,q in report.items() if k!="values"})


if __name__=="__main__":
    src,dest,ms=sys.argv[sys.argv.index("--")+1:]
    check(Path(src),Path(dest),float(ms))