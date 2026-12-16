"""Neutral studio comparison, using the material nodes created by Blender's glTF importer."""
import json
from pathlib import Path
import sys
import bpy
import numpy as np
from mathutils import Matrix,Vector

sys.path.insert(0,str(Path(__file__).resolve().parent))
from render_cycle import set_time


def prepare(path,extra,half,low=False):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s=bpy.context.scene
    s.render.fps=1000
    bpy.ops.import_scene.gltf(filepath=str(path),bone_heuristic="BLENDER",disable_bone_shape=True)
    objects=[x for x in s.objects if x.type=="MESH"]
    mesh,=objects if len(objects)==1 else [x for x in objects if x.name=="Wheel.R rim"]
    material,=mesh.data.materials
    tags=[n for n in material.node_tree.nodes if n.type=="TEX_IMAGE"]
    if (len(tags)!=1+extra or any(not t.image.packed_file for t in tags) or
            len(mesh.data.uv_layers)!=1+extra or not mesh.data.shape_keys):
        raise ValueError("Incomplete material or corrective data")
    if extra:
        node,=[n for n in material.node_tree.nodes if n.type=="BSDF_PRINCIPLED"]
        if not (node.inputs["Metallic"].is_linked and node.inputs["Roughness"].is_linked):
            raise ValueError("Missing PBR map")
    s.render.engine="CYCLES"
    s.cycles.device="CPU"
    s.cycles.samples=10
    s.cycles.use_denoising=False
    s.cycles.use_adaptive_sampling=False
    s.cycles.max_bounces=2
    s.cycles.seed=23
    s.render.resolution_x=s.render.resolution_y=384
    s.render.resolution_percentage=100
    s.render.image_settings.file_format="PNG"
    s.render.image_settings.color_mode="RGBA"
    s.render.film_transparent=True
    s.view_settings.view_transform="Standard"
    s.view_settings.exposure=0
    world=bpy.data.worlds.new("Ambient")
    world.use_nodes=True
    world.node_tree.nodes.get("Background").inputs[0].default_value=(.48,.48,.48,1.)
    if low:world.node_tree.nodes.get("Background").inputs[0].default_value=(.105,.105,.105,1.)
    s.world=world
    def add(data):
        obj=bpy.data.objects.new(data.name,data)
        s.collection.objects.link(obj)
        return obj
    cam=add(bpy.data.cameras.new("Game"))
    s.camera=cam
    cam.data.type="ORTHO"
    lights=[]
    studio=[("Key",-.46,.80,.62,1.96,.28),("Strip",.48,.12,.91,1.15,.20)]
    if half:
        h=Vector((half[0],half[1],1.)).normalized()
        direction=h*(2.*h.z)-Vector((0.,0.,1.))
        studio=[("Key",*direction,2.38,.19),("Fill",-.65,.5,.5,.48,.30)]
        if low:studio=[("Key",*direction,2.85,.22),("Fill",-.65,.5,.5,.35,.30)]
    for label,dx,dy,dz,energy,width in studio:
        obj=add(bpy.data.lights.new(label,"SUN"))
        obj.data.energy=energy
        obj.data.angle=width
        lights.append((obj,Vector((dx,dy,dz)).normalized()))
    return s,mesh,cam,lights


def lighting(folder):
    """Two controlled lighting directions at the same pose of the textured model."""
    config=json.loads((folder/"lighting.json").read_bytes())
    scene,mesh,cam,lights=prepare(Path(config["source"]),True,None)
    key,fill=(item[0] for item in lights)
    key.data.energy=3.7
    key.data.angle=.31
    fill.data.energy=1.1
    scene.cycles.samples=12
    scene.render.resolution_x=scene.render.resolution_y=368
    for row in config["shots"]:
        q=Matrix(row["axes"]).to_quaternion()
        cam.matrix_world=Matrix.Translation(Vector(row["position"]))@q.to_matrix().to_4x4()
        cam.data.ortho_scale=config["span"]
        set_time(scene,config["ms"]*row["p"])
        for j,s in enumerate((-1.,1.)):
            for lamp,direction in [(key,(s*.59,.60,.84)),(fill,(.1,-.28,.97))]:
                lamp.rotation_mode="QUATERNION"
                lamp.rotation_quaternion=(q@Vector(direction)).to_track_quat("Z","Y")
            scene.render.filepath=str(folder/f'light{j}_{row["d"]}_{row["p"]}.png')
            bpy.ops.render.render(write_still=True)
    print("MATERIAL_CHECK",len(config["shots"])*2)


def run(folder,tag=""):
    suffix=tag+"_" if tag else ""
    config=json.loads((folder/(suffix+"cameras.json")).read_bytes())
    original=None
    for extra,path in enumerate([Path(config["original"]),folder/"walk.glb"]):
        s,mesh,cam,lights=prepare(path,extra,config.get("half"),config.get("low",False))
        v=[]
        for row in config["shots"]:
            q=Matrix(row["axes"]).to_quaternion()
            cam.matrix_world=Matrix.Translation(Vector(row["position"]))@q.to_matrix().to_4x4()
            cam.data.ortho_scale=config["span"]
            for light,direction in lights:
                light.rotation_mode="QUATERNION"
                light.rotation_quaternion=(q@direction).to_track_quat("Z","Y")
            set_time(s,config["ms"]*row["p"])
            bpy.context.view_layer.update()
            evaluated=mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
            points=np.empty(len(evaluated.data.vertices)*3,np.float32)
            evaluated.data.vertices.foreach_get("co",points)
            v.append(points)
            s.render.filepath=str(folder/f'{suffix}{extra}_{row["d"]}_{row["p"]}.png')
            bpy.ops.render.render(write_still=True)
        if extra:
            if not np.allclose(v,original,atol=1.e-6,rtol=0):raise ValueError("Posed mesh changed")
        else:original=v
    print("MATCHING_POSITIONS",len(v),len(original[0])//3)


if __name__=="__main__":
    name,*flags=sys.argv[sys.argv.index("--")+1:]
    if flags==["--lighting"]:lighting(Path(name))
    else:run(Path(name),*flags)