"""Measure fixed-camera silhouette agreement and the wrap from the last phase to the first."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


def iou(a, b):
    return np.count_nonzero(a & b, axis=(-1, -2)) / np.count_nonzero(a | b, axis=(-1, -2))


def native_projection(setup, camera):
    """Map native sprite pixel centres to the registered Blender render."""
    width = setup["canvas_size"]
    meters = setup["meters_per_pixel"]
    elevation = math.radians(camera["elevation"])
    anchor_x, anchor_y = setup["anchor"]
    center_y = anchor_y - camera["center_m"][2] * math.cos(elevation) / meters
    scale = camera["height"] * meters / camera["ortho_scale_m"]
    # Pillow samples destination pixels at their centres; the SLP anchor uses integer pixel indices.
    affine = (scale, 0, camera["width"] / 2 - scale * (anchor_x + 0.5),
              0, scale, camera["height"] / 2 - scale * (center_y + 0.5))
    return (width, width), affine


def measure(cycle, rendered, destination=None):
    setup = json.loads((cycle / "cycle-input.json").read_text(encoding="utf-8"))["preset"]
    camera = json.loads((rendered / "render.json").read_text(encoding="utf-8"))
    n, directions = camera["frames"], camera["directions"]
    size, affine = native_projection(setup, camera)
    matches = []
    transitions = []
    first = previous = None
    clipped = 0
    for phase in range(n):
        originals, models = [], []
        for view in range(directions):
            name = f"{view:02}.png"
            with Image.open(cycle / "phases" / f"{phase:02}" / "views" / name) as image:
                originals.append(np.asarray(image.getchannel("A")) > 127)
            with Image.open(rendered / f"{phase:02}" / name) as image:
                alpha = image.getchannel("A")
                bounds = alpha.getbbox()
                if not bounds:
                    raise ValueError(f"Empty render at phase {phase}, view {view}")
                if bounds[0] == 0 or bounds[1] == 0 or bounds[2] == image.width or bounds[3] == image.height:
                    clipped += 1
                projected = alpha.transform(size, Image.Transform.AFFINE,
                                            affine, resample=Image.Resampling.BILINEAR)
                models.append(np.asarray(projected) > 127)
        masks = (np.array(originals), np.array(models))
        matches.append(iou(*masks))
        if first is None:
            first = masks
        else:
            transitions.append([float(np.mean(1 - iou(current, old)))
                                for current, old in zip(masks, previous)])
        previous = masks
    seam = [float(np.mean(1 - iou(a, b))) for a, b in zip(previous, first)]
    scores = np.asarray(matches)
    worst = np.unravel_index(scores.argmin(), scores.shape)
    feet = np.asarray(camera["feet_m"])
    ground = feet[:, :, 2].min(axis=1)
    report = {"frames": n, "views_per_frame": directions, "comparisons": int(scores.size),
              "fixed_projection_mean_iou": float(scores.mean()), "minimum_iou": float(scores.min()),
              "worst_phase": int(worst[0]), "worst_source_view": int(worst[1]), "clipped_views": clipped,
              "per_phase_mean_iou": scores.mean(axis=1).tolist(),
              "per_source_view_mean_iou": scores.mean(axis=0).tolist(),
              "seam_last_to_first_change": {"source": seam[0], "model": seam[1]},
              "adjacent_mean_change": dict(zip(("source", "model"), np.mean(transitions, axis=0).tolist())),
              "adjacent_change_range": [[min(series), max(series)] for series in zip(*transitions)],
              "ground_contact_height_range_m": [float(ground.min()), float(ground.max())]}
    (destination or cycle / "quality.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{scores.size} comparisons; mean fixed-camera IoU {scores.mean():.5f}; "
          f"last/first change: source {seam[0]:.5f}, mesh {seam[1]:.5f}; {clipped} clipped renders")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cycle", type=Path)
    parser.add_argument("--rendered", type=Path)
    args = parser.parse_args()
    measure(args.cycle, args.rendered or args.cycle / "rendered")


if __name__ == "__main__":
    main()
