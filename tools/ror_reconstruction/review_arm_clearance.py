"""Make a registered rear-view comparison and an animated shoulder test from real renders."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw
import trimesh

from measure_cycle import native_projection
from review_walk_audit import font
from rig_gltf import accessor, read_glb, read_mesh
from rig_weights import joint_frames

PAPER = (244, 246, 245)
INK = (25, 45, 50)
MUTED = (66, 87, 94)
FIELD = (37, 52, 59)
TEAL = (83, 201, 168)
SURFACE = (176, 199, 205)


def crop_rgba(path, bounds, size, pixel=False):
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
        rgb = Image.new("RGB", rgba.size, FIELD)
        rgb.paste(rgba, mask=rgba.getchannel("A"))
        return rgb.transform(size, Image.Transform.EXTENT, bounds,
                             resample=Image.Resampling.NEAREST if pixel else Image.Resampling.BICUBIC)


def rig_bounds(affine, box):
    scale, _, dx, _, _, dy = affine
    return tuple(value * scale + off for value, off in zip(box, (dx, dy, dx, dy)))


def phase_sections(model, phase):
    tree, binary = read_glb(model)
    attr = tree["meshes"][0]["primitives"][0]["attributes"]
    v, _, f, _, _ = read_mesh(model)
    v, first, inv = np.unique(v, axis=0, return_index=True, return_inverse=True)
    ids = accessor(tree, binary, attr["JOINTS_0"])[first]
    weights = accessor(tree, binary, attr["WEIGHTS_0"])[first]
    r, t = joint_frames(tree, binary)
    posed = ((np.einsum("vkij,vj->vki", r[phase][ids], v) + t[phase][ids]) * weights[:, :, None]).sum(1)
    mesh = trimesh.Trimesh(posed, inv[f], process=False)
    path = mesh.section(plane_normal=[0, 0, 1], plane_origin=[0, 0, 1.20])
    return sorted(path.discrete, key=lambda a: -np.prod(np.ptp(a[:, :2], axis=0)))


def image_triplet(cycle, before, after, projections, phase, view, bounds, size):
    name = f"{view:02}.png"
    source = crop_rgba(cycle / "phases" / f"{phase:02}" / "views" / name, bounds, size, True)
    images = [crop_rgba(folder / "rendered" / f"{phase:02}" / name, rig_bounds(proj, bounds), size)
              for folder, proj in zip((before, after), projections)]
    return [source, *images]


def draw_contours(draw, loops, cx, cy, scale):
    for i, loop in enumerate(loops):
        xy = loop[:, :2] * [scale, -scale] + [cx, cy]
        draw.polygon([tuple(pt) for pt in xy], fill=SURFACE if i == 0 else TEAL)


def poster(cycle, before, after, tests, projections, dest):
    phase, view = 22, 24
    page = Image.new("RGB", (1230, 826), PAPER)
    d = ImageDraw.Draw(page)
    d.text((32, 18), "Руки и корпус крестьянина", font=font(37, True), fill=INK)
    d.text((34, 74), "Вид со спины  ·  Фаза 22, ракурс 24  ·  Камера и масштаб совпадают", font=font(19), fill=MUTED)
    xs = (34, 427, 820)
    for x, label in zip(xs, ("Игровой спрайт", "Исходный меш", "Исправленный меш")):
        d.text((x, 118), label, font=font(23, True), fill=INK)
    for x, im in zip(xs, image_triplet(cycle, before, after, projections, phase, view,
                                        (42, 23, 130, 100), (374, 327))):
        page.paste(im, (x, 159))
    d.line((34, 514, 1196, 514), fill=(195, 207, 208), width=1)
    d.text((34, 535), "Отведение рук на 55°", font=font(23, True), fill=INK)
    d.text((34, 574), "Одинаковая поза, однотонный материал", font=font(17), fill=MUTED)
    for x, folder, label in zip(xs, tests, ("До правки", "После правки")):
        image = crop_rgba(folder / "abducted-clay.png", (283, 160, 620, 327), (374, 185))
        page.paste(image, (x, 610))
        d.text((x + 10, 617), label, font=font(15, True), fill=(224, 234, 237))
    d.text((820, 535), "Сечение на высоте 1,20 м", font=font(23, True), fill=INK)
    d.text((820, 574), "Вид сверху, та же фаза шага", font=font(17), fill=MUTED)
    d.rectangle((820, 610, 1193, 794), fill=FIELD)
    for idx, (folder, label) in enumerate(zip((before, after), ("До", "После"))):
        y = 658 + 86 * idx
        d.text((832, y-13), label, font=font(16, True), fill=(224, 234, 237))
        draw_contours(d, phase_sections(folder / "villager-rig.glb", phase), 1007, y, 234)
    page.save(dest)


def movie(cycle, before, after, tests, projections, destination, ffmpeg):
    size, fps = (1200, 676), 30
    walk_template = Image.new("RGB", size, PAPER)
    d = ImageDraw.Draw(walk_template)
    d.text((30, 20), "Руки и корпус в цикле ходьбы", font=font(34, True), fill=INK)
    xs = (30, 416, 802)
    for x, label in zip(xs, ("Игровой спрайт", "Исходный меш", "Исправленный меш")):
        d.text((x, 115), label, font=font(22, True), fill=INK)
    cols = (368, 408)
    @lru_cache(maxsize=60)
    def triplet(phase, view):
        return image_triplet(cycle, before, after, projections, phase, view, (42, 15, 130, 113), cols)
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{size[0]}x{size[1]}", "-framerate", str(fps), "-i", "-", "-an", "-c:v",
               "libx264", "-threads", "4", "-crf", "17", "-preset", "fast", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(destination)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        def send(page):
            encoder.stdin.write(page.tobytes())
        for view, speed, title in ((24, 1, "Вид со спины · игровой темп"),
                                   (24, .25, "Вид со спины · замедление в 4 раза"),
                                   (20, .25, "Сзади в три четверти · ракурс 20 · замедление в 4 раза"),
                                   (28, .25, "Сзади в три четверти · ракурс 28 · замедление в 4 раза")):
            for frame in range(81):
                phase = int((frame * speed / (fps * .015) + 1e-8) % 45)
                page = walk_template.copy()
                d = ImageDraw.Draw(page)
                d.text((32, 76), title, font=font(20), fill=MUTED)
                for x, im in zip(xs, triplet(phase, view)):
                    page.paste(im, (x, 160))
                d.text((32, 592), f"Фаза {phase:02} / 44", font=font(19), fill=MUTED)
                d.line((201, 608, 1159, 608), fill=(203, 214, 215), width=3)
                a = round(201 + 958 * phase / 44)
                d.ellipse((a-5, 603, a+5, 613), fill=(31, 134, 117))
                send(page)
        for frame in range(96):
            index = round(np.clip(min(frame / 31, (95-frame) / 31), 0, 1) * 22)
            page = Image.new("RGB", size, PAPER)
            d = ImageDraw.Draw(page)
            d.text((30, 20), "Проверка движения плеч", font=font(34, True), fill=INK)
            d.text((32, 76), "Однотонный материал · обе руки отводятся от корпуса", font=font(20), fill=MUTED)
            for x, folder, label in zip((30, 611), tests, ("Исходный меш", "Исправленный меш")):
                d.text((x, 132), label, font=font(23, True), fill=INK)
                tile = crop_rgba(folder / f"raise-{index:02}.png", (176, 102, 721, 491), (559, 399))
                page.paste(tile, (x, 183))
            angle = f"{index * 2.5:g}".replace(".", ",")
            d.text((32, 610), f"Отведение плеча   {angle}°", font=font(20), fill=MUTED)
            send(page)
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("FFmpeg did not write the comparison")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cycle", type=Path)
    cli.add_argument("before", type=Path)
    cli.add_argument("after", type=Path)
    cli.add_argument("before_test", type=Path)
    cli.add_argument("after_test", type=Path)
    cli.add_argument("--ffmpeg", default="ffmpeg")
    args = cli.parse_args()
    cfg = json.loads((args.cycle / "cycle-input.json").read_bytes())["preset"]
    cameras = [json.loads((p / "rendered" / "render.json").read_bytes()) for p in (args.before, args.after)]
    proj = [native_projection(cfg, c)[1] for c in cameras]
    tests = [args.before_test, args.after_test]
    poster(args.cycle, args.before, args.after, tests, proj, args.after / "arm-comparison.png")
    movie(args.cycle, args.before, args.after, tests, proj, args.after / "arm-comparison.mp4", args.ffmpeg)
