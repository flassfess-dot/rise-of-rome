"""Show the old and new drape on registered camera rays, then orbit both rigs."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

from review_arm_clearance import FIELD, INK, MUTED, PAPER, crop_rgba, image_triplet
from review_walk_audit import font
from review_wrap import COLS, FPS, GREEN, SIZE, score, verify


LABELS = ("Игровой спрайт", "До правки", "После правки")
PAUSE = 22


def labels(draw, columns, y):
    for x, name, color in zip(columns, LABELS, (INK, INK, GREEN)):
        draw.text((x, y), name, font=font(25, True), fill=color)


def review(cycle, models, directory, ffmpeg):
    cfg, camera, _, maps = verify(cycle, models)
    metrics = score(cycle, models, cfg, maps)
    (directory/"game-views.json").write_text(json.dumps(metrics, indent=2)+"\n", encoding="utf-8")
    affine = [mapping[1] for mapping in maps]
    count, dt = camera["frames"], camera["frame_ms"]/1000

    def tiles(phase, view, bounds, size):
        return image_triplet(cycle, *models, affine, phase, view, bounds, size)

    poster = Image.new("RGB", (1248, 1040), PAPER)
    draw = ImageDraw.Draw(poster)
    columns = (24, 430, 836)
    draw.text((24, 12), "Посадка повязки", font=font(36, True), fill=INK)
    draw.text((1224, 22), "Фаза 22    /    Один момент шага", font=font(22), fill=MUTED, anchor="ra")
    labels(draw, columns, 72)
    for row, view in enumerate((16, 20, 24)):
        panels = tiles(PAUSE, view, (46, 65, 126, 125), (388, 291))
        for x, tile in zip(columns, panels):
            poster.paste(tile, (x, 114 + row*305))
    poster.save(directory/"drape-comparison.png")

    @lru_cache(maxsize=46)
    def walk(phase, view, title, speed):
        page = Image.new("RGB", SIZE, PAPER)
        d = ImageDraw.Draw(page)
        d.text((34, 18), title, font=font(38, True), fill=INK)
        d.text((1404, 26), f"Ракурс {view:02}    /    {speed}", font=font(24), fill=MUTED, anchor="ra")
        labels(d, COLS, 95)
        for x, tile in zip(COLS, tiles(phase, view, (46, 48, 126, 144), (440, 528))):
            page.paste(tile, (x, 142))
        d.text((36, 704), f"Фаза {phase:02}", font=font(24, True), fill=INK)
        d.text((1404, 706), f"{count} фаз в цикле", font=font(21), fill=MUTED, anchor="ra")
        for k in range(count):
            x = 36 + round(k*1339/(count-1))
            color = GREEN if k <= phase else (201, 213, 212)
            d.rounded_rectangle((x, 755, x+27, 766), radius=3, fill=color)
        return page

    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
           "-video_size", "1440x810", "-framerate", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
           "-threads", "4", "-crf", "16", "-preset", "fast", "-pix_fmt", "yuv420p", "-movflags",
           "+faststart", str(directory/"drape-comparison.mp4")]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        def send(page, n=1):
            pixels = page.tobytes()
            for _ in range(n):
                encoder.stdin.write(pixels)

        sections = ((20, "Вид сзади в три четверти"), (16, "Вид сбоку"),
                    (24, "Вид со спины"), (28, "Вид с другой стороны"), (8, "Вид спереди"))
        frames = round(4*count*dt*FPS)
        for view, title in sections:
            for i in range(frames):
                phase = int(i/(4*dt*FPS)+1e-8) % count
                send(walk(phase, view, title, "Замедление в 4 раза"))
                if view in (20, 16, 24) and phase == PAUSE and int((i+1)/(4*dt*FPS)+1e-8) != phase:
                    send(walk(phase, view, title, "Стоп-кадр"), FPS)
        for i in range(frames):
            phase = int(i/(dt*FPS)+1e-8) % count
            send(walk(phase, 20, sections[0][1], "Игровой темп"))

        for i in range(round(camera["orbit_frames"]*FPS/camera["movie_fps"])):
            index = round(i*camera["movie_fps"]/FPS)
            page = Image.new("RGB", SIZE, PAPER)
            d = ImageDraw.Draw(page)
            d.text((34, 16), "Ходьба в полный рост", font=font(36, True), fill=INK)
            d.text((1404, 28), "Обзор на 360°    /    Замедление в 2 раза", font=font(22), fill=MUTED, anchor="ra")
            for x, folder, name, color in zip((36, 732), models, LABELS[1:], (INK, GREEN)):
                path = folder/"rendered"/"orbit"/f"{index:04}.png"
                tile = crop_rgba(path, (0, 0, camera["width"], camera["height"]), (461, 676))
                d.text((x, 71), name, font=font(25, True), fill=color)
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
    with TemporaryDirectory(dir=args.after) as temp:
        dest = Path(temp)
        review(args.cycle, (args.before, args.after), dest, args.ffmpeg)
        for file in dest.iterdir():
            file.replace(args.after/file.name)
