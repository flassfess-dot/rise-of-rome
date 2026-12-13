"""Project the colour from registered, visible source pixels into a shared UV atlas."""
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
import trimesh
import xatlas

from orbit import frame_path


def atlas_lookup(uv, faces, size):
    plane = (uv * np.float32([size - 1, 1 - size]) + [0, size - 1]).astype(np.float32)
    triangles = plane[faces]
    ids = Image.new("I", (size, size), 0)
    draw = ImageDraw.Draw(ids)
    for index, polygon in enumerate(triangles.round().astype(np.int32).reshape(-1, 6)):
        draw.polygon(tuple(map(int, polygon)), fill=index + 1)
    ids = np.asarray(ids)
    y, x = np.where(ids > 0)
    selected = ids[y, x] - 1
    tri = triangles[selected]
    delta = np.stack((x, y), axis=1) - tri[:, 0]
    a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]

    def cross(p, q):
        return p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]

    denominator = cross(a, b)
    denominator = np.where(np.abs(denominator) < 1e-10, 1, denominator)
    wa, wb = cross(delta, b) / denominator, cross(a, delta) / denominator
    weights = np.clip(np.stack((1 - wa - wb, wa, wb), axis=1), 0, 1).astype(np.float32)
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
    return y, x, faces[selected], weights


def surface_samples(uv, faces, positions, normals, size):
    y, x, indices, weights = atlas_lookup(uv, faces, size)
    points = (positions[indices] * weights[:, :, None]).sum(axis=1)
    normal = (normals[indices] * weights[:, :, None]).sum(axis=1)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-8)
    return y, x, points, normal


def project_colors(orbit, elevation, source, surface, normals):
    accum = np.zeros((len(surface), 3), np.float32)
    weights = np.zeros(len(surface), np.float32)
    for i in range(orbit.directions):
        basis = orbit.basis(i, elevation)
        coords = surface @ basis.T
        u, v, depth = coords[:, 0] + orbit.anchor[0], coords[:, 1] + orbit.anchor[1], coords[:, 2]
        iu, iv = np.rint(u).astype(int), np.rint(v).astype(int)
        inside = (iu >= 0) & (iu < orbit.canvas_size) & (iv >= 0) & (iv < orbit.canvas_size)
        iu = iu.clip(0, orbit.canvas_size - 1)
        iv = iv.clip(0, orbit.canvas_size - 1)
        zbuffer = np.full((orbit.canvas_size, orbit.canvas_size), -1e4, np.float32)
        np.maximum.at(zbuffer, (iv[inside], iu[inside]), depth[inside])
        near = ndi.maximum_filter(zbuffer, size=3)[iv, iu]
        visibility = np.exp(-np.clip(near - depth - 2, 0, 30))
        facing = np.maximum(0, normals @ basis[2])
        factor = (0.005 + facing ** 5) * visibility * inside
        with Image.open(frame_path(source, i)) as im:
            rgba = np.float32(im.convert("RGBA"))
        alpha = rgba[:, :, 3] > 150
        edge = ndi.distance_transform_edt(alpha).astype(np.float32)
        nearest = ndi.distance_transform_edt(~alpha, return_distances=False, return_indices=True)
        rgb = rgba[nearest[0], nearest[1], :3]
        scale = rgba.shape[0] / orbit.canvas_size
        coords_2d = np.stack(((v + 0.5) * scale - 0.5, (u + 0.5) * scale - 0.5))
        def sample(channel):
            return ndi.map_coordinates(channel, coords_2d, order=1, mode="nearest", prefilter=False)
        weight = factor * (0.0001 + np.minimum(sample(edge) / 5, 1))
        for channel in range(3):
            accum[:, channel] += sample(rgb[:, :, channel]) * weight
        weights += weight
    return np.uint8(np.clip(accum / np.maximum(weights[:, None], 1e-18), 0, 255))


def bake(orbit, elevation, source, vertices, faces, size, output):
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    atlas = xatlas.Atlas()
    atlas.add_mesh(np.ascontiguousarray(mesh.vertices, np.float32),
                   np.ascontiguousarray(mesh.faces, np.uint32))
    options = xatlas.PackOptions()
    options.resolution, options.padding = size, 4
    atlas.generate(pack_options=options)
    mapping, indices, uv = atlas[0]
    indices = indices.astype(np.int32)
    positions = np.ascontiguousarray(mesh.vertices[mapping], np.float32)
    normals = np.ascontiguousarray(mesh.vertex_normals[mapping], np.float32)
    y, x, surface, normal = surface_samples(uv, indices, positions, normals, size)
    pixels = np.zeros((size, size, 3), np.uint8)
    pixels[y, x] = project_colors(orbit, elevation, source, surface, normal)
    valid = np.zeros((size, size), bool)
    valid[y, x] = True
    distance, nearest = ndi.distance_transform_edt(~valid, return_indices=True)
    margin = (distance > 0) & (distance <= 9)
    pixels[margin] = pixels[nearest[0][margin], nearest[1][margin]]
    image = Image.fromarray(pixels)
    image.save(output / "base-color.png")
    material = trimesh.visual.material.PBRMaterial(name="Game colours", baseColorTexture=image,
                                                    metallicFactor=0, roughnessFactor=0.9)
    visual = trimesh.visual.texture.TextureVisuals(uv=uv, material=material)
    # The source rig is Z-up. glTF uses Y-up and metres.
    game_to_gltf = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.float32)
    asset = trimesh.Trimesh((positions @ game_to_gltf.T) * orbit.meters_per_pixel, indices,
                            vertex_normals=normals @ game_to_gltf.T, visual=visual, process=False)
    asset.export(output / "model.glb")


def verify_glb(binary, triangle_count, size):
    """Reload a self-contained export and check the geometry, UVs and embedded colour."""
    scene = trimesh.load(BytesIO(binary), file_type="glb", force="scene", process=False)
    mesh, = scene.geometry.values()
    image = getattr(mesh.visual.material, "baseColorTexture", None)
    if (len(mesh.faces) != triangle_count or mesh.visual.uv is None
            or image is None or image.size != (size, size)):
        raise ValueError("GLB geometry, UVs or embedded colour texture did not round-trip.")
    return mesh
