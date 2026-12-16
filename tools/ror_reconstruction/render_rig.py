"""Open a standard skinned GLB in Blender and render against the existing walk cameras."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0,str(Path(__file__).resolve().parent))
from render_cycle import coordinates, feet, game_camera, set_time


def open_rig(binary, fps, base=1, *, corrective=False):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps, scene.render.fps_base = fps,base
    bpy.ops.import_scene.gltf(filepath=str(binary),bone_heuristic="BLENDER",disable_bone_shape=True)
    arm, = [o for o in scene.objects if o.type=="ARMATURE"]
    mesh, = [o for o in scene.objects if o.type=="MESH"]
    if bool(mesh.data.shape_keys)!=corrective or not any(m.type=="ARMATURE" and m.object==arm for m in mesh.modifiers):
        raise ValueError("The mesh must be deformed by its armature")
    if "Walk" not in bpy.data.actions:
        raise ValueError("Unexpected armature or missing animation")
    material, = mesh.data.materials
    images=[n for n in material.node_tree.nodes if n.type=="TEX_IMAGE"]
    if len(images)==1:
        texture,=images
    elif len(images)==2:
        shader,=[n for n in material.node_tree.nodes if n.type=="BSDF_PRINCIPLED"]
        link,=shader.inputs["Base Color"].links
        texture=link.from_node
        if (texture not in images or len(mesh.data.uv_layers)!=2 or
                not all(shader.inputs[k].is_linked for k in ("Metallic","Roughness"))):
            raise ValueError("Expected distinct colour and metallic-roughness maps")
    else:
        raise ValueError("Unexpected texture layout")
    if any(not t.image or not t.image.packed_file for t in images):
        raise ValueError("The GLB does not contain all of its textures")
    material.node_tree.nodes.active=texture
    # glTF stores joint transforms; preserve the measured lengths for editing and overlays.
    with binary.open("rb") as stream:
        length=struct.unpack("<4s4I",stream.read(20))[3]
        data=json.loads(stream.read(length))
        nodes=data["nodes"]
        if len(arm.data.bones) != len(data["skins"][0]["joints"]):
            raise ValueError("Unexpected armature size after import")
    bpy.context.view_layer.objects.active=arm
    bpy.ops.object.mode_set(mode="EDIT")
    for node in nodes:
        if "length_m" in node.get("extras",{}):
            arm.data.edit_bones[node["name"]].length=node["extras"]["length_m"]
    bpy.ops.object.mode_set(mode="OBJECT")
    return scene,mesh,arm


def save_editable(binary, dest, n, dt):
    from fractions import Fraction
    rate=Fraction(1000/dt).limit_denominator(1001)
    # The Blender 4.5 glTF importer multiplies fps by fps_base when placing keys.
    scene,mesh,arm=open_rig(binary,rate.numerator,1/rate.denominator)
    scene.render.fps_base=rate.denominator
    if not np.allclose(bpy.data.actions["Walk"].frame_range, [0,n], atol=.02):
        raise ValueError("Unexpected key times after importing on the editing timeline")
    scene.frame_start,scene.frame_end=0,n-1
    scene.frame_set(0)
    arm.data.display_type="STICK"
    arm.show_in_front=True
    scene.sync_mode="FRAME_DROP"
    bpy.ops.object.select_all(action="DESELECT")
    arm.select_set(True)
    bpy.context.view_layer.objects.active=arm
    for area in bpy.context.screen.areas:
        if area.type=="VIEW_3D":
            space=area.spaces.active
            space.shading.color_type="TEXTURE"
            if binary.stem=="lion-rig":
                space.shading.light="FLAT"
            space.overlay.show_floor=False
            space.region_3d.view_distance=3.7 if binary.stem=='lion-rig' else 3.0
            space.region_3d.view_location=(0,0,.87)
            space.region_3d.view_rotation=Vector((-1,1,-.60)).to_track_quat("-Z","Y")
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(dest))


def render(cycle, binary, dest, probe, prior=None):
    if prior is None:
        prior=json.loads((cycle/"rendered"/"render.json").read_text(encoding="utf-8"))
    cfg=json.loads((cycle/"cycle-input.json").read_text(encoding="utf-8"))["preset"]
    n,dirs,dt=prior["frames"],prior["directions"],prior["frame_ms"]
    scene,mesh,arm=open_rig(binary,1000)
    def points(ms):
        set_time(scene,ms)
        graph=bpy.context.evaluated_depsgraph_get()
        return coordinates(mesh.evaluated_get(graph))
    first=points(0)
    if np.max(np.abs(points(n*dt+.01)-first))>.0001:
        raise ValueError("The skeletal motion does not close at the end of the clip")
    if np.max(np.abs(points(n//2*dt)-first))<.2:
        raise ValueError("The skinned mesh is not walking")
    _, take=game_camera(scene,Vector(prior["center_m"]),prior["character_height_m"],prior["elevation"],
                        (prior["width"],prior["height"]),prior["ortho_scale_m"])
    if prior.get("lion_baked"):
        scene.display.shading.light="FLAT"
        scene.view_settings.view_transform="Standard"
        scene.view_settings.exposure=0
    phases=range(n)
    if probe:
        samples={45:(0,5,11,17,22,29,34,40,44),40:(0,5,10,15,20,25,30,35,39)}
        phases=samples.get(n,range(0,n,max(1,n//10)))
    angles=range(dirs) if not probe else [(cfg["front_index"]+i*dirs//8)%dirs for i in range(8)]
    contact=[]
    bones=[]
    for phase in phases:
        posed=points(phase*dt)
        contact.append(feet(posed,prior["character_height_m"]))
        bones.append([[list(arm.matrix_world@b.head),list(arm.matrix_world@b.tail)] for b in arm.pose.bones])
        folder=dest/f"{phase:02}"
        folder.mkdir()
        for i in angles:
            take((i-cfg["front_index"])*360/dirs,folder/f"{i:02}.png")
    if not probe:
        folder=dest/"orbit"
        folder.mkdir()
        for f in range(prior["orbit_frames"]):
            t=(f*n*prior["orbit_cycles"]/prior["orbit_frames"]) % n
            set_time(scene,t*dt)
            take(360*f/prior["orbit_frames"],folder/f"{f:04}.png")
    report={**prior,"model_sha256":hashlib.sha256(binary.read_bytes()).hexdigest(),"feet_m":contact,
            "blender":bpy.app.version_string,"bones":len(arm.data.bones),"bone_names":[b.name for b in arm.pose.bones],"bone_segments_m":bones,
            "meshes":1,"sampled_phases":list(phases)}
    (dest/"render.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cycle",type=Path)
    parser.add_argument("rig",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--probe",action="store_true")
    units=parser.add_mutually_exclusive_group()
    units.add_argument("--priest",action="store_true")
    units.add_argument("--lion",action="store_true")
    args=parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    stem="lion-rig" if args.lion else "priest-rig" if args.priest else "villager-rig"
    binary=(args.rig/(stem+".glb")).resolve()
    prior=None
    if args.priest or args.lion:
        walk=json.loads((args.cycle/"aligned/cycle.json").read_bytes())
        prior={k:walk[k] for k in ("frames","directions","frame_ms","elevation")}
        prior.update(movie_fps=60, orbit_cycles=5, orbit_frames=320, width=592, height=864,
                     center_m=[0.,0.,.885], character_height_m=1.77, ortho_scale_m=2.5596)
        if args.lion:
            prior.update(lion_baked=True,orbit_frames=300,orbit_cycles=5,width=864,height=864,center_m=[0.,0.,.61],
                         character_height_m=1.27,ortho_scale_m=3.96)
    target=(args.out or args.rig/"rendered").resolve()
    if target.exists():
        raise FileExistsError(f"Choose a fresh render destination: {target}")
    target.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=target.parent,prefix=".rig-render-") as tmp:
        tmp=Path(tmp)
        stage=tmp/"images"
        stage.mkdir()
        render(args.cycle.resolve(),binary,stage,args.probe,prior)
        if not args.probe:
            info=json.loads((stage/"render.json").read_text(encoding="utf-8"))
            blend=tmp/(stem+".blend")
            save_editable(binary,blend,info["frames"],info["frame_ms"])
            blend.replace(args.rig.resolve()/blend.name)
        stage.rename(target)
    print(target,flush=True)


if __name__=="__main__":
    main()
