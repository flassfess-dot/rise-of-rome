"""Compare silhouettes at the recorded orientation and the pilot's 148-pixel height."""
from math import gcd

import numpy as np
from PIL import Image

from orbit import frame_path


def normalized_mask(path):
    with Image.open(path) as image:
        alpha = image.getchannel("A")
    bounds = alpha.point(lambda value: 255 if value > 80 else 0).getbbox()
    if not bounds:
        raise ValueError(f"No visible pixels in {path}")
    cropped = alpha.crop(bounds)
    width = max(1, round(cropped.width * 148 / cropped.height))
    return np.asarray(cropped.resize((width, 148), Image.Resampling.LANCZOS)) > 127


def silhouette_iou(first, second):
    width = max(first.shape[1], second.shape[1])
    width += width % 2

    def center(mask):
        left = (width - mask.shape[1]) // 2
        return np.pad(mask, ((0, 0), (left, width - mask.shape[1] - left)))

    a, b = center(first), center(second)
    return float((a & b).sum() / (a | b).sum())


def compare_renders(orbit, source, renders):
    matching_angles = gcd(orbit.directions, 8)
    values = {}
    for i in range(matching_angles):
        view = (orbit.front_index + i * orbit.directions // matching_angles) % orbit.directions
        render = renders / f"angle_{i * 8 // matching_angles:02}.png"
        values[360 * i / matching_angles] = silhouette_iou(
            normalized_mask(frame_path(source, view)), normalized_mask(render))
    return {"mean_iou": float(np.mean(list(values.values()))), "iou_by_azimuth": values}
