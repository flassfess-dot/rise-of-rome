"""Draw reference sprites, registered renders, clothing labels and geometric intersection markers."""
import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_cloth import ClothesParser, blue_mask, read_json, views, visible
from measure_cycle import native_projection
from orbit import Orbit

PAPER = (244, 246, 245)
INK = (27, 46, 52)
MUTED = (70, 91, 98)
FIELD = (35, 47, 53)
CLOTH = {"Skirt": (79, 205, 159), "Dress": (194, 139, 232), "Pants": (251, 190, 90)}
DELTA = [(117, 153, 165), (254, 172, 87), (57, 214, 218)]
MARKER = (255, 75, 120)
RUSSIAN = {"Skirt": "юбка", "Dress": "платье", "Pants": "брюки", "Upper-clothes": "верхняя одежда"}


def font(size, bold=False):
    for name in (("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    raise RuntimeError("A Cyrillic font (Segoe UI or DejaVu Sans) is required")


def box_for(mask, pad):
    y, x = np.where(mask)
    return (int(x.min() - pad), int(y.min() - pad), int(x.max() + pad + 1), int(y.max() + pad + 1))


def tile(im, bounds, size, mode, markers=None, affine=None):
    x, y, right, bottom = bounds
    w, h = right - x, bottom - y
    factor = min((size[0] - 14) / w, (size[1] - 8) / h)
    new = (round(w * factor), round(h * factor))
    offset = ((size[0] - new[0]) // 2, (size[1] - new[1]) // 2)
    if affine:
        scale, _, dx, _, _, dy = affine
        bounds = tuple(round(v) for v in (x*scale+dx, y*scale+dy, right*scale+dx, bottom*scale+dy))
    result = Image.new("RGB", size, FIELD)
    result.paste(im.crop(bounds).resize(new, mode), offset)
    if markers is not None:
        draw = ImageDraw.Draw(result)
        for u, v in markers:
            a = offset[0] + (u - x + .5) * new[0] / w
            b = offset[1] + (v - y + .5) * new[1] / h
            draw.ellipse((a-3, b-3, a+3, b+3), fill=MARKER, outline=(255, 233, 239), width=1)
    return result


def make(cycle, rig, audit, parser, destination):
    cfg = read_json(cycle / "cycle-input.json")["preset"]
    orbit = Orbit(**cfg)
    cameras = [read_json(p / "rendered" / "render.json") for p in (cycle, rig)]
    maps = [native_projection(cfg, c) for c in cameras]
    clothes, geometry = read_json(audit / "clothing.json"), read_json(audit / "geometry.json")
    if len({cameras[1]["model_sha256"], clothes["glb_sha256"], geometry["glb_sha256"]}) != 1:
        raise ValueError("The audit reports and renders belong to different models")
    if clothes["segformer"]["weights_sha256"] != parser.model_sha256:
        raise ValueError("Select the weights used in the audit")
    rows = {(r["phase"], r["view"]): r for r in clothes["measurements"]}
    worst = clothes["rig_blue_iou"]
    peak = max(range(len(geometry["phases"])), key=lambda f: geometry["phases"][f]["blue_vs_leg_pairs"])
    samples = [(0, cfg["front_index"], "Опорная поза, вид спереди"),
               (worst["worst_phase"], worst["worst_view"], "Самое большое расхождение подола со спрайтом"),
               (peak, (cfg["front_index"] + 12) % cfg["directions"], "Больше всего пересечений ткани с ногами")]
    page = Image.new("RGB", (1320, 960), PAPER)
    draw = ImageDraw.Draw(page)
    draw.text((34, 20), "Повязка крестьянина в движении", fill=INK, font=font(37, True))
    draw.text((36, 76), f"{clothes['phases']} фаз шага × {clothes['directions']} игровых ракурса  ·  Исходный спрайт и экспорт со скелетом",
              fill=MUTED, font=font(18))
    headings = ["Спрайт игры", "Экспорт GLB", "Классы SegFormer", "Совмещение подола", "Пересечения в 3D"]
    xs = [36 + i * 251 for i in range(5)]
    for x, title in zip(xs, headings):
        draw.text((x, 118), title, fill=INK, font=font(19, True))
    by_id = {i: color for i, label in parser.labels.items() if (color := CLOTH.get(label)) is not None}
    for number, (phase, view, description) in enumerate(samples):
        top = 159 + number * 230
        draw.line((36, top-9, 1282, top-9), fill=(201, 212, 214), width=1)
        draw.text((36, top-4), f"Фаза {phase:02}   /   Ракурс {view:02}     {description}", fill=INK, font=font(17, True))
        src, _, model = views(cycle, rig, phase, view, maps)
        raw_path = rig / "rendered" / f"{phase:02}" / f"{view:02}.png"
        with Image.open(raw_path) as raw:
            sharp = visible(raw.convert("RGBA"), FIELD)
        src_blue, rig_blue = blue_mask(src), blue_mask(model)
        body_box = box_for((np.asarray(src.getchannel("A")) > 100) | (np.asarray(model.getchannel("A")) > 100), 3)
        hem_box = box_for(src_blue | rig_blue, 10)
        pair = parser.predict([src, model])
        base = np.asarray(visible(model, FIELD), dtype=np.float32)
        semantic = np.array(visible(model, FIELD))
        inside = np.asarray(model.getchannel("A")) > 127
        semantic[inside] = (base[inside] * .53).astype(np.uint8)
        for idx, color in by_id.items():
            zone = (pair[1] == idx) & inside
            semantic[zone] = (base[zone] * .15 + np.asarray(color) * .85).astype(np.uint8)
        difference = np.tile(np.asarray(FIELD, dtype=np.uint8), (*rig_blue.shape, 1))
        difference[src_blue & rig_blue], difference[src_blue & ~rig_blue], difference[rig_blue & ~src_blue] = DELTA
        stats = geometry["phases"][phase]
        points = np.asarray(stats["blue_vs_leg_centers_m"]).reshape(-1, 3)
        projection = orbit.basis(view, cameras[1]["elevation"])[:2]
        markers = points @ projection.T / orbit.meters_per_pixel + orbit.anchor
        size = (240, 161)
        smooth, pixel = Image.Resampling.BICUBIC, Image.Resampling.NEAREST
        tiles = [tile(visible(src, FIELD), body_box, size, pixel),
                 tile(sharp, body_box, size, smooth, affine=maps[1][1]),
                 tile(Image.fromarray(semantic), body_box, size, pixel),
                 tile(Image.fromarray(difference), hem_box, size, pixel),
                 tile(sharp, hem_box, size, smooth, markers=markers, affine=maps[1][1])]
        row = rows[phase, view]
        captions = [f"Метка сети · {RUSSIAN.get(row[key], row[key])}" for key in ("source_blue_majority", "rig_blue_majority")]
        digits = f"{100 * row['rig_blue_iou']:.1f}".replace(".", ",")
        captions += ["Разметка на модели", f"Совпадение · {digits} %", f"Пар треугольников · {stats['blue_vs_leg_pairs']}"]
        for x, label, pic in zip(xs, captions, tiles):
            page.paste(pic, (x, top + 25))
            draw.text((x, top + 191), label, fill=MUTED, font=font(16))
    legends = [(36, "Классы сети", [(CLOTH["Skirt"], "юбка"), (CLOTH["Dress"], "платье"), (CLOTH["Pants"], "брюки")]),
               (515, "Контур", list(zip(DELTA, ("совпал", "только игра", "только GLB"))))]
    for x, title, labels in legends:
        draw.text((x, 863), title, fill=INK, font=font(17, True))
        x += int(draw.textlength(title, font=font(17, True))) + 17
        for color, name in labels:
            draw.rounded_rectangle((x, 870, x+12, 882), radius=2, fill=color)
            draw.text((x+19, 863), name, fill=MUTED, font=font(17))
            x += int(draw.textlength(name, font=font(17))) + 38
    draw.ellipse((36, 913, 48, 925), fill=MARKER)
    draw.text((58, 906), "Точки показывают места пересечения сетки, в том числе скрытые тканью. Нумерация фаз и ракурсов начинается с 0.",
              font=font(17), fill=MUTED)
    destination.parent.mkdir(exist_ok=True, parents=True)
    page.save(destination)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cycle", type=Path)
    cli.add_argument("rig", type=Path)
    cli.add_argument("audit", type=Path)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    make(args.cycle, args.rig, args.audit, ClothesParser(args.model, None), args.output)
