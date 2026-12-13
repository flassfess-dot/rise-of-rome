"""Make an H.264 review film from Blender's synchronized renders of the animated GLB."""
import argparse
from functools import lru_cache
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIZE = (1440, 810)
FIXED_ANGLES = (0, 45, 90, 180)
ANGLE_NAMES = {0: "Спереди", 45: "Три четверти", 90: "В профиль", 180: "Сзади", 270: "В профиль"}
INK = (235, 239, 238)
MUTED = (167, 180, 183)
ACCENT = (225, 180, 119)


def typeface(size, bold=False):
    candidates = ("segoeuisb.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")
    for candidate in candidates:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            pass
    raise RuntimeError("Install Segoe UI or DejaVu Sans for the Cyrillic captions.")


def backdrop():
    y, x = np.mgrid[:SIZE[1], :SIZE[0]]
    glow = np.exp(-((x - 720) / 850) ** 2 - ((y - 385) / 520) ** 2)
    rgb = np.array([24, 31, 37]) + glow[:, :, None] * [16, 18, 19]
    return Image.fromarray(rgb.astype(np.uint8))


def estimate_speed(feet, frame_ms):
    feet = np.asarray(feet)
    following = np.roll(feet, -1, axis=0)
    supporting = np.argmin(np.maximum(feet[:, :, 2], following[:, :, 2]), axis=1)
    movement = (following - feet)[np.arange(len(feet)), supporting, 1]
    return float(np.median(movement) * 1000 / frame_ms)


def projection(yaw, elevation, density, origin, center_z):
    a, e = math.radians(yaw), math.radians(elevation)
    ca, sa, ce, se = math.cos(a), math.sin(a), math.cos(e), math.sin(e)

    def xy(x, y, z):
        return (origin[0] + density * (ca * x + sa * y),
                origin[1] + density * (se * sa * x - se * ca * y - ce * (z - center_z)))
    return xy


def contact_shadow(image, project, feet, ground, density):
    # A soft contact cue follows the measured sole of each foot in the ground plane.
    px, py = project(0, 0, ground)
    radius = int(density * 0.91)
    left, top = round(px - radius), round(py - radius * 0.62)
    sx, sy = radius * 2, round(radius * 1.24)
    mask = Image.new("L", (sx, sy))
    draw = ImageDraw.Draw(mask)
    angles = np.linspace(0, math.tau, 22, endpoint=False)
    for x, y, z in sorted(feet, key=lambda p: -p[2]):
        lift = max(0, z - ground)
        intensity = max(0.13, 0.45 - lift * 2.8)
        for level in range(7, 0, -1):
            spread = level / 7
            rx, ry = (0.058 + lift * 0.35) * (1 + spread), (0.12 + lift * 0.3) * (1 + spread)
            ring = [project(x + rx * math.cos(a), y + ry * math.sin(a), ground) for a in angles]
            draw.polygon([(u - left, v - top) for u, v in ring],
                         fill=round(255 * intensity * (1 - 0.98 * spread) ** 1.5))
    image.paste((12, 17, 20), (left, top, left + sx, top + sy), mask)


def floor_marks(image, project, travel, ground):
    draw = ImageDraw.Draw(image)
    spacing = 0.50
    for ix in range(-10, 11):
        for iy in range(-9, 10):
            x, y = ix * spacing, iy * spacing + travel % spacing
            fade = max(0, 1 - (x / 4.4) ** 2 - (y / 3.8) ** 2)
            if fade <= 0:
                continue
            u, v = project(x, y, ground)
            if not (32 < u < image.width - 32 and 134 < v < image.height - 58):
                continue
            fade *= min(1, max(0, (v - 330) / 250))
            base = image.getpixel((round(u), round(v)))
            color = tuple(int(c + fade * delta) for c, delta in zip(base, (32, 36, 36)))
            draw.line([project(x - 0.024, y, ground), project(x + 0.024, y, ground)], fill=color, width=2)
            draw.line([project(x, y - 0.024, ground), project(x, y + 0.024, ground)], fill=color, width=2)


def text_header(image, label, title_font, note_font):
    draw = ImageDraw.Draw(image)
    draw.text((64, 51), "Ходьба крестьянина", anchor="lm", fill=INK, font=title_font)
    draw.text((SIZE[0] - 64, 53), label, anchor="rm", fill=ACCENT, font=note_font)
    draw.line((64, 96, SIZE[0] - 64, 96), fill=(66, 77, 80), width=1)


def make_movie(cycle, rendered, ffmpeg):
    info = json.loads((rendered / "render.json").read_text(encoding="utf-8"))
    cfg = json.loads((cycle / "cycle-input.json").read_text(encoding="utf-8"))["preset"]
    count, fps, dt = info["frames"], info["movie_fps"], info["frame_ms"] / 1000
    if cfg["directions"] % 8:
        raise ValueError("The fixed review cameras require directions at 45-degree intervals.")
    ground = cfg["ground_z"] * cfg["meters_per_pixel"]
    center_z, elevation = info["center_m"][2], info["elevation"]
    speed = estimate_speed(info["feet_m"], info["frame_ms"])
    duration = count * dt
    normal_cycles = 6
    normal_frames = round(normal_cycles * duration * fps)
    slow_frames = round(2 * duration * fps)
    directions = cfg["directions"]
    groups = [tuple((offset + quarter * directions // 4) * 360 / directions for quarter in range(4))
              for offset in range(directions // 4)]
    if slow_frames < count:
        raise ValueError("Increase the movie frame rate to display each source phase in the slow section.")
    section_frames = [normal_frames, len(groups) * slow_frames]
    base = backdrop()
    title, note, label_font = typeface(43, True), typeface(25), typeface(23)
    centers = [202, 547, 893, 1238]
    panel_height, hero_height = 655, 714
    def actor(image, path, height, origin, project, phase):
        density = height / info["ortho_scale_m"]
        contact_shadow(image, project, info["feet_m"][phase], ground, density)
        width = round(info["width"] * height / info["height"])
        with Image.open(path) as raw:
            rgba = raw.resize((width, height), Image.Resampling.LANCZOS)
        at = (round(origin[0] - width / 2), round(origin[1] - height / 2))
        image.paste(rgba, at, rgba.getchannel("A"))

    # Keep one cycle of compositions in memory; adjacent film frames often share a pose.
    @lru_cache(maxsize=count)
    def fixed(phase, azimuths):
        image = base.copy()
        for x, deg in zip(centers, azimuths):
            view = (cfg["front_index"] + round(deg * directions / 360)) % directions
            origin = (x, 412)
            project = projection(deg, elevation, panel_height / info["ortho_scale_m"], origin, center_z)
            actor(image, rendered / f"{phase:02}" / f"{view:02}.png", panel_height, origin, project, phase)
            angle_text = f"{deg:g}°".replace(".", ",")
            name = ANGLE_NAMES.get(deg)
            caption = f"{name}  ·  {angle_text}" if name else angle_text
            ImageDraw.Draw(image).text((x, 752), caption, anchor="mm", fill=MUTED, font=label_font)
        return image

    def orbit(frame):
        n = info["orbit_frames"]
        phase = frame * info["orbit_cycles"] * count // n % count
        yaw = 360 * frame / n
        game_time = duration * info["orbit_cycles"] * frame / n
        travel = speed * game_time
        total_travel = speed * duration * info["orbit_cycles"]
        follow = 0.75 * travel + 0.125 * total_travel
        offset = follow - travel
        density = hero_height / info["ortho_scale_m"]
        # Follow the walker's projected height while retaining horizontal parallax.
        dy = -density * math.sin(math.radians(elevation)) * math.cos(math.radians(yaw)) * offset
        origin = (SIZE[0] * 0.5, 423 - dy)
        camera = projection(yaw, elevation, density, origin, center_z)
        subject_origin = camera(0, offset, center_z)
        image = base.copy()
        floor_marks(image, camera, follow, ground)
        subject = projection(yaw, elevation, density, subject_origin, center_z)
        actor(image, rendered / "orbit" / f"{frame:04}.png", hero_height, subject_origin, subject, phase)
        text_header(image, "Круговой обзор  ·  ×0,5", title, note)
        ImageDraw.Draw(image).text((64, 749), f"Азимут камеры  {round(yaw) % 360}°",
                                   anchor="lm", fill=MUTED, font=label_font)
        return image

    with TemporaryDirectory(dir=cycle) as tmp:
        result = Path(tmp) / "walk-cycle.mp4"
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(fps), "-i", "pipe:0", "-an",
               "-c:v", "libx264", "-threads", "4", "-preset", "fast", "-crf", "17",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(result)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            sections = [(FIXED_ANGLES, normal_cycles, normal_frames, "Игровой темп  ·  ×1")]
            sections.extend((angles, 1, slow_frames, f"Все {directions} направления  ·  ×0,5")
                            for angles in groups)
            for azimuths, cycles, frames, heading in sections:
                for index in range(frames):
                    phase = index * cycles * count // frames % count
                    image = fixed(phase, azimuths).copy()
                    text_header(image, heading, title, note)
                    encoder.stdin.write(image.tobytes())
            fixed.cache_clear()
            for index in range(info["orbit_frames"]):
                encoder.stdin.write(orbit(index).tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("FFmpeg could not finish the review film")
        result.replace(cycle / result.name)
    report = {"fps": fps, "size": list(SIZE), "fixed_angles": list(FIXED_ANGLES),
              "slow_angle_groups": groups, "slow_frames_per_group": slow_frames,
              "frames_by_section": section_frames + [info["orbit_frames"]],
              "seconds": (sum(section_frames) + info["orbit_frames"]) / fps,
              "tracking_shot_speed_m_per_game_second": speed}
    (cycle / "movie.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(cycle / "walk-cycle.mp4")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cycle", type=Path)
    parser.add_argument("--rendered", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    make_movie(args.cycle, args.rendered or args.cycle / "rendered", args.ffmpeg)


if __name__ == "__main__":
    main()
