"""Measure and film the reloaded, skinned GLB with the same orthographic cameras."""
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from night_hull import render
from rig_gltf import read_glb, accessor, read_mesh, joint_frames


def playback(path):
    tree, data = read_glb(path)
    v, _, f, uv, rgb = read_mesh(path)
    attrs = tree["meshes"][0]["primitives"][0]["attributes"]
    ids = accessor(tree, data, attrs["JOINTS_0"])
    w = accessor(tree, data, attrs["WEIGHTS_0"])
    rot, pos = joint_frames(tree, data)
    if (f.min() < 0 or f.max() >= len(v) or len(uv) != len(v) or rgb.shape[0] != rgb.shape[1]
            or len(rgb) < 2 or not np.isfinite(uv).all() or not np.allclose(w.sum(1), 1)):
        raise ValueError("Invalid vertex indices, UVs, weights or atlas")
    from refine_correct_glb import animated_input
    inputs=animated_input(tree,data,v,len(rot))
    xyz = np.stack([(w[:, :, None]*(np.einsum("vkij,vj->vki", r[ids], v)+t[ids])).sum(1)
                    for v, r, t in zip(inputs, rot, pos)])
    if not np.isfinite(xyz).all():
        raise ValueError("Invalid poses")
    a, b = np.concatenate((f[:, :2], f[:, 1:], f[:, ::2])).T
    length = np.linalg.norm(v[a]-v[b], axis=1)
    stretch = [np.linalg.norm(points[a]-points[b], axis=1)/np.maximum(length, 1e-8) for points in xyz]
    return xyz, np.ascontiguousarray(f), np.ascontiguousarray(uv), np.ascontiguousarray(rgb), stretch


def pairs(lib, seq, playback_data, degrees, d):
    xyz, faces, uv, rgb, _ = playback_data
    o = seq.orbit
    basis = o.basis(d, degrees)
    for p, points in enumerate(xyz):
        projected = (points / o.meters_per_pixel) @ basis.T
        projected[:, :2] += o.anchor
        model = render(lib, projected, faces, uv, rgb, o.canvas_size)
        src = seq.frame(d, p)
        yield src, Image.fromarray(model)


def similarity(a, b):
    src, model = np.asarray(a), np.asarray(b)
    x, y = src[:, :, 3] > 127, model[:, :, 3] > 127
    same = x & y
    iou = np.count_nonzero(same)/max(1, np.count_nonzero(x | y))
    error = np.abs(src[same, :3].astype(float)-model[same, :3]).mean() if same.any() else 255
    return iou, float(error)


BG = "#101820"
FG = "#eef3f6"
ACCENT = "#67dfc1"


@lru_cache(None)
def font(size, bold=False):
    return ImageFont.truetype("C:/Windows/Fonts/arial" + ("bd" if bold else "") + ".ttf", size)


def tile(im, source, x, y, size):
    pic = source.resize((size, size), Image.Resampling.BICUBIC)
    im.paste(pic, (x-size//2, y-size//2), pic)


def spread(unit, pair, d, p, n, score, label="Цикл ходьбы"):
    frame = Image.new("RGB", (1152, 648), BG)
    pen = ImageDraw.Draw(frame)
    pen.text((36, 24), unit.name, FG, font(31, True))
    pen.text((1116, 32), f"{label}     /     D{d:02}     /     {p+1:02} из {n}", ACCENT,
             font(21, True), anchor="ra")
    pen.line((36, 79, 1116, 79), "#41515e", 1)
    pen.line((576, 93, 576, 560), "#2c3b47", 1)
    for x, pic, title in zip((297, 855), pair, ("Оригинал", "3D  /  черновик")):
        tile(frame, pic, x, 323, 468)
        pen.text((x, 569), title, FG, font(25, True), anchor="mm")
    pen.text((576, 612), f"Совпадение силуэта   {score:.1%}", ACCENT, font(19), anchor="mm")
    return frame


def audit(lib, seq, unit, folder, degrees, tick):
    data = playback(folder/"walk.glb")
    if len(data[0]) != seq.period:
        raise ValueError("Wrong number of keys")
    scores = []
    errors = []
    worst = (2.,)
    for d in range(32):
        if d % 8 == 0:
            tick(f"Проверка ракурсов · {d+1}/32")
        rows = []
        for p, pair in enumerate(pairs(lib, seq, data, degrees, d)):
            iou, err = similarity(*pair)
            rows.append((iou, err))
            if iou < worst[0]:
                worst = (iou, d, p, pair)
        scores.append([r[0] for r in rows])
        errors.append([r[1] for r in rows])
    score, d, p, pair = worst
    spread(unit, pair, d, p, seq.period, score, "Наибольшее расхождение").save(folder/"worst.png")
    detail = dict(iou=scores, rgb_mae=errors, edge_ratio_p01_p99=np.percentile(
        data[-1], [1, 99], axis=1).T.tolist())
    (folder/"measurements.json").write_text(json.dumps(detail, indent=1), encoding="utf-8")
    info = dict(mean=float(np.mean(scores)), worst=score, view=d, phase=p,
                color_error=float(np.mean(errors)), stretch_p99=float(np.percentile(data[-1], 99)),
                compression_p01=float(np.percentile(data[-1], 1)))
    return info, scores, data


def movie(lib, seq, unit, folder, degrees, scores, data, tick, threads, *, nvenc=False):
    # Seven longer views, then eight pages covering the entire orbit.
    tmp = folder/"building.mp4"
    env = os.environ.copy()
    if nvenc:
        # Only the encoder gets access to the GPU.
        env.pop("CUDA_VISIBLE_DEVICES", None)
        codec = ["-c:v", "h264_nvenc", "-preset", "p4", "-tune", "hq", "-rc", "vbr",
                 "-cq", "17", "-b:v", "0"]
    else:
        codec = ["-c:v", "libx264", "-threads", str(threads), "-preset", "veryfast", "-crf", "17"]
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "1152x648", "-r", "30", "-i", "-", "-an", "-filter_threads", "1",
           *codec,
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
    n = seq.period
    count = 0
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, env=env) as encoder:
        for i, d in enumerate((12, 8, 0, 20, 24, 16, 10)):
            tick(f"Сравнение · {i+1}/7")
            frames = list(pairs(lib, seq, data, degrees, d))
            # Two real-time loops, then one slow loop on the last view.
            length = max(1, round(30*unit.ms*n/1000))
            timeline = [int(j*n/length) for j in range(length)]*2 if i < 6 else [
                j//2 for j in range(n*2)]
            for p in timeline:
                im = spread(unit, frames[p], d, p, n, scores[d][p],
                            "Скорость игры" if i < 6 else "Медленный просмотр")
                encoder.stdin.write(im.tobytes())
                count += 1
        for start in range(0, 32, 4):
            tick(f"Обзор 32 ракурсов · {start//4+1}/8")
            streams = [pairs(lib, seq, data, degrees, d) for d in range(start, start+4)]
            for p, group in enumerate(zip(*streams)):
                im = Image.new("RGB", (1152, 648), BG)
                pen = ImageDraw.Draw(im)
                pen.text((28, 17), unit.name, FG, font(24, True))
                pen.text((1124, 19), f"Оригинал   /   3D       •       Фаза {p+1:02} из {n}",
                         ACCENT, font(20), anchor="ra")
                for i, pair in enumerate(group):
                    d = start+i
                    x, y = i%2*576, i//2*292+56
                    pen.rectangle((x+10, y, x+566, y+285), "#1b2935")
                    pen.text((x+288, y+16), f"D{d:02}    {scores[d][p]:.0%}", ACCENT,
                             font(18, True), anchor="mm")
                    tile(im, pair[0], x+152, y+154, 252)
                    tile(im, pair[1], x+424, y+154, 252)
                encoder.stdin.write(im.tobytes())
                count += 1
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("FFmpeg failed")
    actual = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
                                      "-count_frames", "-show_entries", "stream=nb_read_frames",
                                      "-of", "csv=p=0", str(tmp)], text=True)
    if int(actual) != count:
        raise ValueError("Incomplete comparison movie")
    tmp.replace(folder/"comparison.mp4")
    return count


def issue_sheet(lib, seq, folder, degrees, scores, data, peak):
    """Three distinct weak views with discrepancy overlays plus the peak contact phase."""
    sheet = Image.new("RGB", (1100, 1000), BG)
    pen = ImageDraw.Draw(sheet)
    for x, name in ((140, "Оригинал"), (406, "3D"), (672, "Контуры")):
        pen.text((x, 30), name, FG, font(22, True), anchor="mm")
    pen.text((830, 17), "Лишнее в 3D", "#ff8e72", font(18))
    pen.text((830, 41), "Не хватает в 3D", ACCENT, font(18))
    order = np.argsort(np.min(scores, axis=1))
    candidates = [(int(d), int(np.argmin(scores[d]))) for d in order[:3]]
    phase = round(peak) % seq.period
    candidates.append((int(np.argmin(np.array(scores)[:, phase])), phase))
    for k, (d, p) in enumerate(candidates):
        a, b = next(pair for i, pair in enumerate(pairs(lib, seq, data, degrees, d)) if i == p)
        x, y = np.asarray(a)[:, :, 3] > 127, np.asarray(b)[:, :, 3] > 127
        img = np.zeros((*x.shape, 4), np.uint8)
        img[x & y] = (87, 107, 126, 255)
        img[x & ~y] = (103, 223, 193, 255)
        img[y & ~x] = (255, 142, 114, 255)
        mid = k*232+183
        pen.line((30, mid-115, 1070, mid-115), "#354653")
        for cx, src in zip((140, 406, 672), (a, b, Image.fromarray(img))):
            tile(sheet, src, cx, mid, 224)
        pen.text((830, mid-37), f"D{d:02}   /   Фаза {p+1}", FG, font(22, True))
        pen.text((830, mid-2), f"Силуэт    {scores[d][p]:.1%}", ACCENT, font(19))
        if k == 3:
            pen.text((830, mid+33), "Рядом с пиком контактов", FG, font(16))
    sheet.save(folder/"issues.png")
