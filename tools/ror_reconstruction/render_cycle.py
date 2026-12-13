"""Render and validate the packaged Walk clip in Blender. Run via blender --background --python."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import bpy
from mathutils import Vector
import numpy as np


def set_time(scene, milliseconds):
    frame = math.floor(milliseconds)
    scene.frame_set(frame, subframe=milliseconds - frame)


def check_active(objects, expected, time_ms):
    set_time(bpy.context.scene, time_ms)
    graph = bpy.context.evaluated_depsgraph_get()
    for i, obj in enumerate(objects):
        scale = np.array(obj.evaluated_get(graph).scale)
        if not np.allclose(scale, 1 if i == expected else 0):
            raise ValueError(f"Incorrect Walk pose at {time_ms} ms: {obj.name} has scale {scale}")


def coordinates(obj):
    local = np.empty(len(obj.data.vertices) * 3, np.float32)
    obj.data.vertices.foreach_get("co", local)
    transform = np.asarray(obj.matrix_world)
    return local.reshape(-1, 3) @ transform[:3, :3].T + transform[:3, 3]


def feet(points, height):
    contacts = []
    for side in (-1, 1):
        half = points[points[:, 0] * side > height * 0.012]
        low = half[:, 2].min()
        sole = half[half[:, 2] < low + 0.032 * height]
        contacts.append([float(np.median(sole[:, 0])), float(np.median(sole[:, 1])), float(low)])
    return contacts


def game_camera(scene, center, height, elevation_degrees, resolution, ortho_scale=None):
    lens = bpy.data.cameras.new("Game orthographic camera")
    lens.type = "ORTHO"
    lens.ortho_scale = height * 1.16 if ortho_scale is None else ortho_scale
    camera = bpy.data.objects.new("Camera", lens)
    scene.collection.objects.link(camera)
    scene.camera = camera
    scene.render.engine = "BLENDER_WORKBENCH"
    shading = scene.display.shading
    shading.light = "STUDIO"
    shading.studio_light = "paint.sl"
    shading.color_type = "TEXTURE"
    shading.show_shadows = False
    shading.show_cavity = False
    shading.show_specular_highlight = False
    scene.display.render_aa = "8"
    width, length = resolution
    scene.render.resolution_x, scene.render.resolution_y = width, length
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = 1.3
    elevation = math.radians(elevation_degrees)

    def render(yaw_deg, path):
        yaw = math.radians(yaw_deg)
        vector = Vector((math.sin(yaw) * math.cos(elevation),
                         -math.cos(yaw) * math.cos(elevation), math.sin(elevation)))
        camera.location = center + vector * height * 3.2
        camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)

    return lens, render


def render_clip(cycle, output):
    info = json.loads((cycle / "cycle.json").read_text(encoding="utf-8"))
    config = json.loads((cycle / "cycle-input.json").read_text(encoding="utf-8"))["preset"]
    count, directions = info["frames"], info["views_per_frame"]
    dt = info["frame_ms"]
    movie_fps, orbit_cycles = 60, 4
    orbit_frames = round(count * dt / 1000 * 2 * orbit_cycles * movie_fps)
    if orbit_frames < 1:
        raise ValueError("Cycle too short to produce a preview")
    binary = cycle / "walk.glb"
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 1000
    scene.render.fps_base = 1
    bpy.ops.import_scene.gltf(filepath=str(binary))
    if "Walk" not in bpy.data.actions:
        raise ValueError("The GLB contains no Walk animation")
    objects = [scene.objects[f"phase_{i:02}"] for i in range(count)]
    if len([o for o in scene.objects if o.type == "MESH"]) != count:
        raise ValueError("Unexpected mesh count in Walk animation")
    for obj in objects:
        mat = obj.active_material
        texture = next((n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE"), None)
        if texture is None or not texture.image.packed_file:
            raise ValueError(f"No embedded texture on {obj.name}")
        mat.node_tree.nodes.active = texture
    check_active(objects, 0, 0)
    check_active(objects, 0, count * dt + 0.01)
    check_active(objects, 0, dt * 0.5)

    bounds = coordinates(objects[0])[:, 2]
    height = float(bounds.max() - bounds.min())
    center = Vector((0, 0, float((bounds.max() + bounds.min()) * 0.5)))
    width, length = 480, 704
    lens, render = game_camera(scene, center, height, info["elevation"], (width, length))

    orbit_frames_by_phase = [[] for _ in range(count)]
    for frame in range(orbit_frames):
        phase = frame * count * orbit_cycles // orbit_frames % count
        orbit_frames_by_phase[phase].append(frame)
    contact = []
    (output / "orbit").mkdir()
    for phase in range(count):
        check_active(objects, phase, (phase + 0.5) * dt)
        points = coordinates(objects[phase])
        contact.append(feet(points, height))
        for i, obj in enumerate(objects):
            obj.hide_render = i != phase
        layer = output / f"{phase:02}"
        layer.mkdir()
        for i in range(directions):
            yaw = (i - config["front_index"]) * 360 / directions
            render(yaw, layer / f"{i:02}.png")
        for frame in orbit_frames_by_phase[phase]:
            render(360 * frame / orbit_frames, output / "orbit" / f"{frame:04}.png")
        print(f"Rendered phase {phase+1}/{count}", flush=True)

    with binary.open("rb") as stream:
        model_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    report = {"blender": bpy.app.version_string, "model_sha256": model_hash,
              "frames": count, "directions": directions, "frame_ms": dt, "movie_fps": movie_fps,
              "orbit_frames": orbit_frames, "orbit_cycles": orbit_cycles,
              "width": width, "height": length, "center_m": list(center), "character_height_m": height,
              "ortho_scale_m": lens.ortho_scale, "elevation": info["elevation"],
              "feet_m": contact}
    (output / "render.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cycle", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    cycle = args.cycle.resolve()
    target = (args.out or cycle / "rendered").resolve()
    if target.exists():
        raise FileExistsError(f"Render output already exists: {target}. Choose a new --out.")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".render-") as tmp:
        output = Path(tmp) / "images"
        output.mkdir()
        render_clip(cycle, output)
        output.rename(target)
    print(target, flush=True)


if __name__ == "__main__":
    main()
