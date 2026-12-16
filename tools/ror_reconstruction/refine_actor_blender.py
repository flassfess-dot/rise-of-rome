"""Verify the assembled clip against three independent imports, including the loop boundary."""
from pathlib import Path
import json
import sys
import bpy
import numpy as np
from mathutils.kdtree import KDTree

sys.path.insert(0,str(Path(__file__).resolve().parent))
from render_cycle import coordinates,set_time


def read_scene(files,rest,record,inside):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.render.fps=1000
    scene.render.fps_base=1.
    nearest=KDTree(len(rest))
    for i,point in enumerate(rest):nearest.insert(point,i)
    nearest.balance()
    objects=[]
    ids=[]
    for path in files:
        prior=set(scene.objects)
        bpy.ops.import_scene.gltf(filepath=str(path),bone_heuristic="BLENDER",disable_bone_shape=True)
        added=set(scene.objects)-prior
        arms=[obj for obj in added if obj.type=="ARMATURE"]
        keys=list(record) if path.stem=="assembly" else [path.stem]
        if len(arms)!=len(keys):raise ValueError("Check number of independent skeletons")
        meshes=[obj for obj in added if obj.type=="MESH"]
        expected={m:k for k in keys for m in record[k]["meshes"]}
        if set(expected)!={o.name for o in meshes}:raise ValueError(f"Unexpected objects in {path}")
        for obj in meshes:
            key=expected[obj.name]
            arm,=[m.object for m in obj.modifiers if m.type=="ARMATURE"]
            if arm not in arms or len(arm.data.bones)!=record[key]["joints"]:
                raise ValueError("Mesh follows a different rig")
            if not all(b.name.startswith(key+".") for b in arm.data.bones):raise ValueError("Foreign joint")
            bind=[nearest.find(p) for p in coordinates(obj)]
            lookup=np.array([i for _,i,_ in bind])
            if max(err for _,_,err in bind)>.00001 or (inside[lookup]!=key).any():
                raise ValueError("Driver ownership or rest position")
            ids.append(lookup)
            objects.append(obj)
    order=np.concatenate(ids)
    if len(np.unique(order))!=len(rest):raise ValueError("Missing surface")
    return scene,objects,order


def verify(src,folder,ms):
    with np.load(src/"correction.npz") as data,np.load(src/"standing.npz") as pack:
        rest=data["base"]
        poses=data["points"]
        scale=float(data["scale"])
        roles=pack["roles"]
        inside=np.where(roles=="Driver","archer",np.where(roles=="Horse","horse","chariot"))
    record=json.loads((folder/"split.json").read_bytes())["objects"]
    if len(poses)!=45 or set(inside)!=set(record):raise ValueError("Check registered clip")
    cases=[[folder/"assembly.glb"],[folder/(key+".glb") for key in record]]
    frames=2*len(poses)+1
    reference=np.empty((frames,len(rest),3),np.float32)
    peak=0.
    imported=0.
    checked=[]
    for i,files in enumerate(cases):
        scene,objects,index=read_scene(files,rest*scale,record,inside)
        graph=bpy.context.evaluated_depsgraph_get()
        for t in range(frames):
            set_time(scene,t*ms*.5)
            v=np.vstack([coordinates(obj.evaluated_get(graph)) for obj in objects])/scale
            if not i:reference[t,index]=v
            if not i and not t%2 and t//2<len(poses):checked.append(reference[t].copy())
            peak=max(peak,float(np.max(np.linalg.norm(v-reference[t,index],axis=1))))
            if not t%2:
                target=poses[t//2%len(poses),index]
                imported=max(imported,float(np.max(np.linalg.norm(v-target,axis=1))))
    if max(peak,imported)>=.008:raise ValueError(f"Desynchronised parts {peak}, {imported}")
    np.save(folder/"blender.npy",np.asarray(checked))
    report=dict(phases=len(poses),checked=frames,separation_error_px=peak,source_error_px=imported,
                vertices=len(rest),counts={key:int((inside==key).sum()) for key in record})
    (folder/"split.motion.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("Combined imports",report,flush=True)


if __name__=="__main__":
    src,dest,ms=sys.argv[sys.argv.index("--")+1:]
    verify(Path(src),Path(dest),float(ms))