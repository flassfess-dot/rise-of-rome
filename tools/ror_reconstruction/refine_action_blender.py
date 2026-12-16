"""Check imported GLB node motion at exact game timestamps in Blender."""
import json
from pathlib import Path
import sys

import bpy
import numpy as np


def audit(folder):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene
    scene.render.fps=1000
    scene.render.fps_base=1.
    bpy.ops.import_scene.gltf(filepath=str(folder/"body.glb"))
    info=json.loads((folder/"body.json").read_bytes())
    root=scene.objects["Carriage"]
    meshes=[ob for ob in scene.objects if ob.type=="MESH"]
    if {ob.name for ob in meshes}!=set(info["parts"]) or not all(o.parent==root for o in meshes):
        raise ValueError("Check body tree")
    anim=root.animation_data
    actions={a.name:a for a in bpy.data.actions}
    print(folder.name,list(actions),[tr.name for tr in anim.nla_tracks],flush=True)
    anim.use_nla=False
    errors={}
    with np.load(folder/"sample.npz") as samples:
        for name in ("Walk","Idle","Attack","Fall_start"):
            action,=[a for key,a in actions.items() if key==name or key.startswith(name+"_") or key.startswith(name+" ")]
            anim.action=action
            if len(action.slots)==1:anim.action_slot=action.slots[0]
            times=samples[name+"_t"]*1000.
            ref=samples[name+"_pose"]
            values=[]
            for ms,expected in zip(times,ref,strict=True):
                scene.frame_set(int(ms),subframe=float(ms-int(ms)))
                bpy.context.view_layer.update()
                values.append(max(np.max(np.abs(np.asarray(ob.matrix_world)-expected)) for ob in meshes))
            errors[name]=dict(keys=len(times),error=float(max(values)))
    print("Blender",folder.name,errors,flush=True)
    if max(r["error"] for r in errors.values())>.00002:raise ValueError("Imported pose mismatch")
    (folder/"blender.json").write_text(json.dumps(errors,indent=2),encoding="utf-8")


for path in sys.argv[sys.argv.index("--")+1:]:audit(Path(path))