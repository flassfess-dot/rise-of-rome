"""Render the embedded material of a GLB at eight registered angles in Blender."""
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector


def aim(obj, point):
    obj.rotation_euler = (point - obj.location).to_track_quat("-Z", "Y").to_euler()


def softbox(scene, name, center, size, offset, watts):
    light = bpy.data.lights.new(name, "AREA")
    light.energy = watts * size * size
    light.shape = "DISK"
    light.size = 1.7 * size
    obj = bpy.data.objects.new(name, light)
    scene.collection.objects.link(obj)
    obj.location = center + Vector(offset) * size
    aim(obj, center)


def render(source, dest, front_yaw, elevation):
    dest.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(source))
    scene = bpy.context.scene
    corners = [o.matrix_world @ Vector(p) for o in scene.objects if o.type == "MESH" for p in o.bound_box]
    if not corners:
        raise ValueError("GLB has no mesh objects.")
    low = Vector(tuple(min(c[i] for c in corners) for i in range(3)))
    high = Vector(tuple(max(c[i] for c in corners) for i in range(3)))
    center = (low + high) * 0.5
    size = max(high - low)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = 560, 664
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "AgX"
    scene.world = bpy.data.worlds.new("Neutral studio")
    scene.world.use_nodes = True
    background = scene.world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (0.82, 0.82, 0.82, 1)
    background.inputs["Strength"].default_value = 0.6
    softbox(scene, "Front key", center, size, (-1.6, -2.3, 2.4), 115)
    softbox(scene, "Back fill", center, size, (1.6, 1.5, 1.7), 82)
    softbox(scene, "Side fill", center, size, (1.6, -1.7, 0.9), 45)
    lens = bpy.data.cameras.new("Orbit")
    lens.type = "ORTHO"
    lens.ortho_scale = size * 1.22
    camera = bpy.data.objects.new("Orbit camera", lens)
    scene.collection.objects.link(camera)
    scene.camera = camera
    tilt = math.radians(elevation)
    for i in range(8):
        yaw = math.radians(front_yaw + 45 * i)
        direction = Vector((math.sin(yaw) * math.cos(tilt), -math.cos(yaw) * math.cos(tilt), math.sin(tilt)))
        camera.location = center + direction * size * 3.2
        aim(camera, center)
        scene.render.filepath = str(dest / f"angle_{i:02}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    source, dest, front, elevation = sys.argv[sys.argv.index("--") + 1:]
    render(Path(source), Path(dest), float(front), float(elevation))
