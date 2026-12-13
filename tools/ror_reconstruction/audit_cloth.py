"""Compare the visible blue garment with the game sprites, optionally using local SegFormer weights."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_cycle import iou, native_projection


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def views(cycle, rig, phase, view, maps):
    name = Path(f"{phase:02}") / f"{view:02}.png"
    with Image.open(cycle / "phases" / name.parent / "views" / name.name) as im:
        original = im.convert("RGBA")
    images = [original]
    for folder, (size, affine) in zip((cycle, rig), maps):
        with Image.open(folder / "rendered" / name) as im:
            projected = im.convert("RGBA").transform(size, Image.Transform.AFFINE, affine,
                                                      resample=Image.Resampling.BILINEAR)
        images.append(projected)
    return images


def blue_mask(im):
    r, g, b, a = np.asarray(im, dtype=np.int16).transpose(2, 0, 1)
    return (a > 127) & (b > 1.25 * r) & (b > 1.15 * g) & (b - r > 12)


def visible(im, background=(196, 198, 200)):
    rgb = Image.new("RGB", im.size, background)
    rgb.paste(im, mask=im.getchannel("A"))
    return rgb


class ClothesParser:
    def __init__(self, path, device):
        import torch
        from transformers import SegformerForSemanticSegmentation
        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        cfg = read_json(path / "preprocessor_config.json")
        self.size = cfg["size"] if isinstance(cfg["size"], int) else cfg["size"]["height"]
        self.mean = torch.tensor(cfg["image_mean"], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg["image_std"], device=self.device).view(1, 3, 1, 1)
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            str(path), use_safetensors=True, local_files_only=True).to(self.device).eval()
        self.labels = self.model.config.id2label
        self.model_sha256 = hashlib.sha256((path / "model.safetensors").read_bytes()).hexdigest()

    def predict(self, images):
        torch = self.torch
        width, height = images[0].size
        arrays = [np.asarray(visible(im).resize((self.size, self.size),
                                               Image.Resampling.BILINEAR)) for im in images]
        with torch.inference_mode():
            batch = torch.from_numpy(np.stack(arrays)).to(self.device).permute(0, 3, 1, 2).float() / 255
            with torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
                logits = self.model((batch - self.mean) / self.std).logits
            mapped = torch.nn.functional.interpolate(logits.float(), size=(height, width),
                                                     mode="bilinear", align_corners=False)
            return mapped.argmax(dim=1).to(torch.uint8).cpu().numpy()


def summary(rows, key):
    values = np.asarray([row[key] for row in rows])
    worst = rows[int(values.argmin())]
    return {"mean": float(values.mean()), "p05": float(np.quantile(values, .05)),
            "min": float(values.min()), "worst_phase": worst["phase"], "worst_view": worst["view"]}


def measure(cycle, rig, out, parser, batch_pairs):
    setup = read_json(cycle / "cycle-input.json")["preset"]
    cameras = [read_json(folder / "rendered" / "render.json") for folder in (cycle, rig)]
    camera = cameras[1]
    digest = hashlib.sha256((rig / "villager-rig.glb").read_bytes()).hexdigest()
    if digest != camera["model_sha256"]:
        raise ValueError("The reference renders belong to another GLB")
    maps = [native_projection(setup, c) for c in cameras]
    rows = []
    hist = {name: Counter() for name in ("source", "rig")}
    votes = {name: Counter() for name in hist}
    for phase in range(camera["frames"]):
        for start in range(0, camera["directions"], batch_pairs):
            cases = []
            for view in range(start, min(start + batch_pairs, camera["directions"])):
                source, old, rigged = views(cycle, rig, phase, view, maps)
                first, previous, current = [blue_mask(im) for im in (source, old, rigged)]
                if not all(mask.any() for mask in (first, previous, current)):
                    raise ValueError(f"No visible blue at phase {phase}, view {view}")
                row = {"phase": phase, "view": view, "previous_blue_iou": float(iou(first, previous)),
                       "rig_blue_iou": float(iou(first, current)),
                       "rig_silhouette_iou": float(iou(np.asarray(source.getchannel("A")) > 127,
                                                       np.asarray(rigged.getchannel("A")) > 127))}
                rows.append(row)
                cases.append((source, rigged, first, current, row))
            if parser:
                labels = parser.predict([im for entry in cases for im in entry[:2]])
                for i, (source, rigged, first, current, row) in enumerate(cases):
                    for j, (name, image, mask) in enumerate((("source", source, first), ("rig", rigged, current))):
                        prediction = labels[2 * i + j]
                        ids, counts = np.unique(prediction[mask], return_counts=True)
                        hist[name].update({parser.labels[int(k)]: int(n) for k, n in zip(ids, counts)})
                        label = parser.labels[int(ids[counts.argmax()])]
                        votes[name][label] += 1
                        row[f"{name}_blue_majority"] = label
                        row[f"{name}_seg_foreground_iou"] = float(iou(
                            prediction != 0, np.asarray(image.getchannel("A")) > 127))
        if phase % 5 == 0:
            print(f"Measured phase {phase + 1}/{camera['frames']}", flush=True)
    report = {"glb_sha256": digest, "phases": camera["frames"], "directions": camera["directions"],
              "pairs": len(rows), "mask_rule": "A>127, B>1.25*R, B>1.15*G, B-R>12 (8-bit sRGB)",
              "registration": "fixed game camera and native sprite canvas",
              "previous_blue_iou": summary(rows, "previous_blue_iou"), "rig_blue_iou": summary(rows, "rig_blue_iou"),
              "rig_silhouette_iou": summary(rows, "rig_silhouette_iou")}
    if parser:
        report["segformer"] = {"weights_sha256": parser.model_sha256, "device": str(parser.device),
                               "images": 2 * len(rows), "labels": parser.labels,
                               "dominant_label_per_blue_region": votes, "blue_pixel_labels": hist,
                               "source_foreground_iou": summary(rows, "source_seg_foreground_iou"),
                               "rig_foreground_iou": summary(rows, "rig_seg_foreground_iou")}
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps({**report, "measurements": rows}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("pairs", "previous_blue_iou", "rig_blue_iou",
                                                   "rig_silhouette_iou")}), flush=True)
    if parser:
        print(votes, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cycle", type=Path)
    cli.add_argument("rig", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--model", type=Path, help="Local mattmdjaga/segformer_b2_clothes directory")
    cli.add_argument("--device", choices=["cpu", "cuda"])
    cli.add_argument("--batch-pairs", type=int, default=4)
    args = cli.parse_args()
    if args.batch_pairs < 1:
        cli.error("--batch-pairs must be positive")
    parser = ClothesParser(args.model, args.device) if args.model else None
    measure(args.cycle, args.rig, args.output, parser, args.batch_pairs)


if __name__ == "__main__":
    main()
