"""Estimate the game camera on held-out views, then carve the visual hull."""
import fast_simplification
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.measure import marching_cubes
import torch
from torch.nn import functional as F

from orbit import frame_path


def carve(orbit, distances, elevation, pitch, views, tolerate_one=False):
    axes = [torch.arange(a, b, pitch, dtype=torch.float32, device="cuda")
            for a, b in zip(orbit.volume_min, orbit.volume_max)]
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    points = grid.reshape(-1, 3)
    minimum = torch.full((len(points),), torch.inf, device="cuda")
    if tolerate_one:
        second = minimum.clone()
    for i in views:
        axes_2d = torch.from_numpy(orbit.basis(i, elevation)[:2].T.copy()).cuda()
        xy = points @ axes_2d
        xy[:, 0] += orbit.anchor[0]
        xy[:, 1] += orbit.anchor[1]
        xy.mul_(2 / (orbit.canvas_size - 1)).sub_(1)
        samples = F.grid_sample(distances[i][None, None], xy.reshape(1, -1, 1, 2),
                                padding_mode="border", align_corners=True).reshape(-1)
        if tolerate_one:
            second = torch.minimum(second, torch.maximum(minimum, samples))
        minimum = torch.minimum(minimum, samples)
    # A single direction can miss a thin feature by a pixel. The ground plane caps the soles.
    field = second if tolerate_one else minimum
    field = torch.minimum(field, points[:, 2] - orbit.ground_z)
    return field.reshape(grid.shape[:3]).cpu().numpy()


def score_elevation(orbit, masks, distances, elevation):
    pitch = 1.65
    field = carve(orbit, distances, elevation, pitch, range(0, orbit.directions, 2))
    points = np.argwhere(field > 0).astype(np.float32) * pitch + np.float32(orbit.volume_min)
    scores = []
    for i in range(1, orbit.directions, 2):
        xy = np.rint(points @ orbit.basis(i, elevation)[:2].T + orbit.anchor).astype(int)
        xy = xy[((xy >= 0) & (xy < orbit.canvas_size)).all(axis=1)]
        image = np.zeros_like(masks[i])
        image[xy[:, 1], xy[:, 0]] = True
        image = ndi.binary_closing(image, iterations=1)
        scores.append((image & masks[i]).sum() / (image | masks[i]).sum())
    return float(np.mean(scores))


def reconstruct_shape(orbit, source, target_faces, *, elevation=None):
    masks = []
    for i in range(orbit.directions):
        with Image.open(frame_path(source, i)) as im:
            mask = np.array(im.getchannel("A")) > 127
        if not mask.any():
            raise ValueError(f"View {i} has an empty silhouette.")
        masks.append(mask)
    distances = np.float32([ndi.distance_transform_edt(m) - ndi.distance_transform_edt(~m)
                            for m in masks])
    distances = torch.from_numpy(distances).cuda()
    if elevation is None:
        coarse = range(16, 49, 4)
        scores = {a: score_elevation(orbit, masks, distances, a) for a in coarse}
        best = max(scores, key=scores.get)
        for a in range(best - 3, best + 4):
            if a not in scores:
                scores[a] = score_elevation(orbit, masks, distances, a)
        best = max(scores, key=scores.get)
    else:
        best = elevation
        scores = {best: score_elevation(orbit, masks, distances, best)}
    pitch = 0.65
    hull = carve(orbit, distances, best, pitch, range(orbit.directions), tolerate_one=True)
    smoothed = ndi.gaussian_filter(hull, 0.95)
    verts, faces, _, _ = marching_cubes(smoothed, level=-0.05, spacing=(pitch,) * 3,
                                         allow_degenerate=False, gradient_direction="ascent")
    verts += np.float32(orbit.volume_min)
    if len(faces) > target_faces:
        verts, faces = fast_simplification.simplify(verts.astype(np.float64), faces.astype(np.int32),
                                                    target_count=target_faces)
    tri = verts[faces]
    signed_volume = (np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) * tri[:, 0]).sum()
    if signed_volume < 0:
        faces = faces[:, [0, 2, 1]]
    return verts, faces, best, scores
