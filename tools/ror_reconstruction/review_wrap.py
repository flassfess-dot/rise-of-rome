"""Compare registered game frames and both GLBs, with the original 0.1 mm intersection test."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from audit_cloth import blue_mask
from measure_cycle import iou, native_projection
from orbit import Orbit
from review_arm_clearance import FIELD, INK, MUTED, PAPER, crop_rgba, image_triplet
from review_walk_audit import font


SIZE = (1440, 810)
FPS = 30
GREEN = (17, 116, 95)
CORAL = (201, 60, 53)
MARKER = (255, 97, 73)
COLS = (36, 500, 964)
TILE = (440, 460)
BOUNDS = (42, 57, 130, 149)


def read(path):
    return json.loads(path.read_bytes())


def overlay_contacts(image, row, orbit, camera, view, bounds):
    points = np.asarray(row["blue_vs_leg_centers_m"]).reshape(-1, 3)
    if not len(points):
        return
    projection = orbit.basis(view, camera["elevation"])[:2]
    xy = points @ projection.T / orbit.meters_per_pixel + orbit.anchor
    xy = (xy + .5 - bounds[:2]) * (np.array(image.size) / np.subtract(bounds[2:], bounds[:2]))
    draw = ImageDraw.Draw(image)
    visible = []
    for x, y in xy:
        if all((x-u)**2 + (y-v)**2 > 32**2 for u, v in visible):
            visible.append((x, y))
            draw.ellipse((x-22, y-22, x+22, y+22), outline=(255, 223, 188), width=2)
        draw.ellipse((x-4, y-4, x+4, y+4), fill=MARKER, outline=(255, 208, 170))


def timeline(draw, rows, current):
    draw.text((36, 662), "Пересечения повязки с ногами по фазам шага", font=font(20, True), fill=INK)
    draw.text((1404, 662), "Красным отмечены фазы с пересечениями", font=font(18), fill=MUTED, anchor="ra")
    for j, (name, data) in enumerate(zip(("До", "После"), rows)):
        y = 714 + 34*j
        draw.text((36, y-5), name, font=font(18, True), fill=INK)
        for k, row in enumerate(data):
            x = 132 + 28*k
            color = CORAL if row["blue_vs_leg_pairs"] else (130, 197, 178)
            draw.rounded_rectangle((x, y, x+24, y+16), radius=3, fill=color)
    x = 132 + 28*current
    draw.rounded_rectangle((x-3, 708, x+27, 770), outline=INK, width=3, radius=5)


def verify(cycle, models):
    cfg = read(cycle/"cycle-input.json")["preset"]
    cameras, rows, maps = [], [], []
    for folder in models:
        camera = read(folder/"rendered"/"render.json")
        audit = read(folder/"geometry.json")
        digest = hashlib.sha256((folder/"villager-rig.glb").read_bytes()).hexdigest()
        if not (digest == camera["model_sha256"] == audit["glb_sha256"]):
            raise ValueError(f"Stale geometry report or renders for {folder}")
        if audit["plane_tolerance_m"] != .0001 or len(audit["phases"]) != cfg["frames_per_direction"]:
            raise ValueError("Both comparisons require the same 0.1 mm geometry test")
        cameras.append(camera)
        maps.append(native_projection(cfg, camera))
        rows.append(audit["phases"])
    for k in ("frames", "directions", "width", "height", "center_m", "elevation", "ortho_scale_m",
              "frame_ms", "orbit_frames", "orbit_cycles", "movie_fps"):
        if cameras[0][k] != cameras[1][k]:
            raise ValueError(f"Camera or timing mismatch in {k}")
    dense = read(models[1]/"motion.json")
    if (dense["glb_sha256"] != cameras[1]["model_sha256"] or dense["cycle"]["all"]["poses"]
            or dense["loop_vertex_error_m"] > .00001 or dense["plane_tolerance_m"] > .000001
            or dense["samples"] < 8 * cfg["frames_per_direction"]):
        raise ValueError("This walk has not passed the dense intersection check")
    return cfg, cameras[0], rows, maps


def score(cycle, models, cfg, maps):
    scores = []
    for phase in range(cfg["frames_per_direction"]):
        for view in range(cfg["directions"]):
            name = Path(f"{phase:02}") / f"{view:02}.png"
            with Image.open(cycle/"phases"/name.parent/"views"/name.name) as im:
                source = im.convert("RGBA")
            row = []
            for folder, (size, affine) in zip(models, maps):
                with Image.open(folder/"rendered"/name) as im:
                    frame = im.convert("RGBA").transform(size, Image.Transform.AFFINE, affine,
                                                       resample=Image.Resampling.BILINEAR)
                row.append([iou(blue_mask(source), blue_mask(frame)),
                            iou(np.asarray(source.getchannel("A")) > 127, np.asarray(frame.getchannel("A")) > 127)])
            scores.append(row)
    averages = np.mean(scores, axis=0)
    return {"pairs_per_model": len(scores),
            **{name: {"blue_iou": float(values[0]), "silhouette_iou": float(values[1])}
               for name, values in zip(("before", "after"), averages)}}


def movie(cycle, models, cfg, camera, rows, maps, directory, ffmpeg):
    orbit = Orbit(**cfg)
    projections = [mapping[1] for mapping in maps]
    count, dt = camera["frames"], camera["frame_ms"] / 1000
    peak = max(range(count), key=lambda k: rows[0][k]["blue_vs_leg_pairs"])

    @lru_cache(maxsize=55)
    def walk(phase, view, title, diagnostic=False):
        bounds = (52, 70, 118, 139) if diagnostic else BOUNDS
        tiles = image_triplet(cycle, *models, projections, phase, view, bounds, TILE)
        page = Image.new("RGB", SIZE, PAPER)
        d = ImageDraw.Draw(page)
        d.text((34, 18), "Набедренная повязка в движении", font=font(36, True), fill=INK)
        d.text((1404, 26), f"Фаза {phase:02}    ·    Всего {count}", font=font(24, True), fill=MUTED, anchor="ra")
        d.text((36, 69), title, font=font(21), fill=MUTED)
        for i, (x, label, tile) in enumerate(zip(COLS, ("Игровой спрайт", "До правки", "После правки"), tiles)):
            d.text((x, 113), label, font=font(24, True), fill=INK)
            if diagnostic and i:
                overlay_contacts(tile, rows[i-1][phase], orbit, camera, view, bounds)
            page.paste(tile, (x, 155))
            if i:
                pairs = rows[i-1][phase]["blue_vs_leg_pairs"]
                d.text((x, 620), f"Пар треугольников с пересечением   {pairs}", font=font(18, True),
                       fill=CORAL if pairs else GREEN)
        timeline(d, rows, phase)
        return page

    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
           "-video_size", "1440x810", "-framerate", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
           "-threads", "4", "-crf", "16", "-preset", "fast", "-pix_fmt", "yuv420p", "-movflags",
           "+faststart", str(directory/"wrap-comparison.mp4")]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        def send(page):
            encoder.stdin.write(page.tobytes())

        sections = ((24, 1, "Вид со спины   ·   Игровой темп"),
                    (24, .25, "Вид со спины   ·   Замедление в 4 раза"),
                    (20, .25, "Сзади в три четверти   ·   Камера 20   ·   Замедление в 4 раза"),
                    (28, .25, "Сзади в три четверти   ·   Камера 28   ·   Замедление в 4 раза"))
        for view, speed, title in sections:
            for frame in range(round(4 * count * dt * FPS)):
                phase = int(frame * speed / (FPS * dt) + 1e-8) % count
                send(walk(phase, view, title))
        detail = "Вид спереди   ·   Точки показывают проекцию пересечений в 3D   ·   Замедление в 4 раза"
        still = walk(peak, orbit.front_index, "Вид спереди   ·   Точки показывают проекцию пересечений в 3D", True)
        still.save(directory/"wrap-comparison.png")
        for frame in range(round(4 * count * dt * FPS)):
            phase = int(frame / (4 * FPS * dt) + 1e-8) % count
            send(walk(phase, orbit.front_index, detail, True))
            if phase == peak and int((frame+1) / (4 * FPS * dt) + 1e-8) != peak:
                for _ in range(round(1.5 * FPS)):
                    send(still)
        orbit_len = camera["orbit_frames"]
        for frame in range(round(orbit_len * FPS / camera["movie_fps"])):
            index = round(frame * camera["movie_fps"] / FPS)
            page = Image.new("RGB", SIZE, PAPER)
            d = ImageDraw.Draw(page)
            d.text((34, 18), "Обход модели на 360°", font=font(36, True), fill=INK)
            d.text((1404, 28), "Замедление в 2 раза", font=font(21), fill=MUTED, anchor="ra")
            for x, folder, label in zip((36, 732), models, ("До правки", "После правки")):
                tile = crop_rgba(folder/"rendered"/"orbit"/f"{index:04}.png", (0, 0, 480, 704), (461, 676))
                d.text((x, 76), label, font=font(24, True), fill=INK)
                d.rectangle((x, 115, x+671, 790), fill=FIELD)
                page.paste(tile, (x+105, 115))
            send(page)
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("FFmpeg could not finish the comparison")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cycle", type=Path)
    cli.add_argument("before", type=Path)
    cli.add_argument("after", type=Path)
    cli.add_argument("--ffmpeg", default="ffmpeg")
    args = cli.parse_args()
    models = (args.before, args.after)
    cfg, camera, rows, maps = verify(args.cycle, models)
    with TemporaryDirectory(dir=args.after) as temp:
        dest = Path(temp)
        movie(args.cycle, models, cfg, camera, rows, maps, dest, args.ffmpeg)
        for file in dest.iterdir():
            file.replace(args.after/file.name)
    metrics = score(args.cycle, models, cfg, maps)
    (args.after/"game-views.json").write_text(json.dumps(metrics, indent=2)+"\n", encoding="utf-8")
    print(metrics)
