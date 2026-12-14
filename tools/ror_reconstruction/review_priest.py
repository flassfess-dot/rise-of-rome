"""Evaluate the entire stored sheet and show aligned sprite / single GLB / armature."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from measure_cycle import iou, native_projection
from orbit import Orbit
from priest_align import PERIOD, SHIFT, source_file
from reconstruct_cycle import sha256, write_json
from review_walk_audit import font


def read(file):
    return json.loads(file.read_bytes())


def metrics(cycle, rig):
    cfg = read(cycle/"cycle-input.json")["preset"]
    cam = read(rig/"rendered/render.json")
    audit = read(rig/"geometry.json")
    digest = sha256(rig/"priest-rig.glb")
    if cam["model_sha256"] != digest or audit["glb_sha256"] != digest:
        raise ValueError("Stale render or collision audit")
    assert cam["frames"]==PERIOD and cam["sampled_phases"] == list(range(PERIOD))
    size, affine = native_projection(cfg,cam)
    unique, complete, robe = [], [], []
    clipped = 0
    for view in range(cfg["directions"]):
        for raw in range(cfg["frames_per_direction"]):
            phase = (raw+view*SHIFT) % PERIOD
            name = f"{view:02}.png"
            with Image.open(cycle/f"phases/{raw:02}/views"/name) as image:
                a = np.asarray(image.getchannel("A"))>127
            with Image.open(rig/f"rendered/{phase:02}"/name) as image:
                alpha = image.getchannel("A")
                x,y,r,b = alpha.getbbox()
                if min(x,y,image.width-r,image.height-b) < 1:
                    clipped += 1
                projected = alpha.transform(size, Image.Transform.AFFINE, affine, Image.Resampling.BILINEAR)
                b = np.asarray(projected)>127
            value = float(iou(a,b))
            complete.append([value,phase,view,raw])
            if raw<PERIOD:
                unique.append(value)
                robe.append(float(iou(a[116:],b[116:])))
    worst = min(complete)
    aligned = read(cycle/"aligned/cycle.json")
    result = dict(glb_sha256=digest, raw_frames=len(complete), unique_pairs=len(unique),
                  mean_all_iou=float(np.mean([row[0] for row in complete])),
                  mean_unique_iou=float(np.mean(unique)), lower_image_iou=float(np.mean(robe)),
                  worst_iou=worst[0], worst_phase=worst[1], worst_view=worst[2],
                  worst_raw_index=worst[3], clipped=clipped, alignment=aligned["calibration"],
                  repeat_max_mae=aligned["repeat_max_mae"])
    write_json(rig/"registered.json",result)
    print(result,flush=True)
    return cfg,cam,result


PAPER = (242, 245, 243)
FIELD = (32, 46, 54)
INK = (24, 45, 54)
MUTED = (61, 87, 94)
TEAL = (9, 119, 99)
MINT = (86, 239, 209)
GOLD = (249, 189, 92)
SIZE = (1536,864)
FPS = 30
COLUMNS = (28,528,1028)


def panel(path, tile, scale, transform=None, pixel=False):
    width, height = tile
    a = 1/scale
    x, y = 112.5 - width*a*.5, 113.0 - height*a*.5
    with Image.open(path) as im:
        if transform is not None:
            mul, _, dx, _, _, dy = transform
            x, y, a = x*mul+dx, y*mul+dy, a*mul
        pic = im.convert("RGBA").transform(tile, Image.Transform.AFFINE,(a,0,x,0,a,y),
                           Image.Resampling.NEAREST if pixel else Image.Resampling.BICUBIC)
        base = Image.new("RGB",tile,FIELD)
        base.paste(pic,mask=pic.getchannel("A"))
        return base


def overlay(image, cam, orbit, phase, view, scale):
    shadow = Image.blend(Image.new("RGB",image.size,(16,27,35)),image,.5)
    segments = np.array(cam["bone_segments_m"][phase])
    names = cam["bone_names"]
    proj = orbit.basis(view,cam["elevation"])[:2]
    xy = segments @ proj.T / orbit.meters_per_pixel + np.array(orbit.anchor) + .5
    xy = (xy - [112.5,113.])*scale + np.array(image.size)*.5
    lines = Image.new("RGBA",(image.width*2,image.height*2))
    pen = ImageDraw.Draw(lines)
    for name, pair in zip(names,xy*2):
        a,b = map(tuple,pair)
        if name.startswith("Robe"):
            u,v = a
            pen.ellipse((u-4,v-4,u+4,v+4),fill=GOLD,outline=FIELD,width=1)
    for name, pair in zip(names,xy*2):
        if name.startswith("Robe"):
            continue
        a,b = map(tuple,pair)
        color = GOLD if name=="Crook" else MINT
        pen.line((a,b), fill=(14,32,40), width=10)
        pen.line((a,b), fill=color, width=5)
        for u,v in (a,b):
            pen.ellipse((u-7,v-7,u+7,v+7),fill=color,outline=FIELD,width=2)
    lines = lines.resize(image.size,Image.Resampling.LANCZOS)
    shadow.paste(lines,mask=lines.getchannel("A"))
    return shadow


def movie(cycle,rig,folder,cfg,cam,measured,ffmpeg):
    orbit = Orbit(**cfg)
    _, affine = native_projection(cfg,cam)
    tile = (480,664)
    scale = 2.80
    def layout(title,note):
        page = Image.new("RGB",SIZE,PAPER)
        d = ImageDraw.Draw(page)
        d.text((26,13),title,font=font(36,True),fill=INK)
        d.text((1508,24),note,font=font(23),fill=MUTED,anchor="ra")
        return page,d

    def labels(d, columns, titles):
        for x,title in zip(columns,titles):
            d.text((x,72),title,font=font(24,True),fill=TEAL if title.startswith("3D") else INK)

    @lru_cache(maxsize=42)
    def triplet(phase,view):
        sprite = panel(source_file(cycle,phase,view),tile,scale,pixel=True)
        rigged = panel(rig/f"rendered/{phase:02}/{view:02}.png",tile,scale,affine)
        bones = overlay(rigged,cam,orbit,phase,view,scale)
        return sprite,rigged,bones

    def closeup(phase,view,note):
        page,d = layout("Жрец   /   Цикл ходьбы",note)
        labels(d,COLUMNS,("Игровой спрайт","3D-модель","Скелет и управление тканью"))
        for x,image in zip(COLUMNS,triplet(phase,view)):
            page.paste(image,(x,116))
        d.text((28,804),f"Ракурс {view:02}    /    Фаза {phase:02}",font=font(21,True),fill=INK)
        for j in range(PERIOD):
            x = 340 + j*20
            d.rounded_rectangle((x,815,x+16,824),radius=3,fill=TEAL if j<=phase else (196,211,208))
        d.text((1508,805),"40 фаз    ·    32 ракурса",font=font(20),fill=MUTED,anchor="ra")
        return page

    def gallery(phase,first):
        page,d = layout("Жрец   /   Все направления",f"Ракурсы {first:02}–{first+7:02}    ·    Замедление в 2,5 раза")
        for j in range(8):
            view = first+j
            x,y = 28+(j%4)*373, 90+(j//4)*370
            d.text((x,y),f"{view:02}    Игра",font=font(20,True),fill=INK)
            d.text((x+182,y),"3D",font=font(20,True),fill=TEAL)
            dim = (176,288)
            page.paste(panel(source_file(cycle,phase,view),dim,1.05,pixel=True),(x,y+40))
            page.paste(panel(rig/f"rendered/{phase:02}/{view:02}.png",dim,1.05,affine),(x+179,y+40))
        return page

    closeup(2,12,"Вид в три четверти").save(folder/"priest-comparison.png")
    cmd = [ffmpeg,"-v","error","-f","rawvideo","-pix_fmt","rgb24","-s","1536x864","-r",str(FPS),
           "-i","-","-an","-c:v","libx264","-threads","5","-crf","16","-preset","fast",
           "-pix_fmt","yuv420p","-movflags","+faststart",str(folder/"priest-comparison.mp4")]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        def send(page):
            encoder.stdin.write(page.tobytes())
        frame_count = FPS*PERIOD*cam["frame_ms"]/1000
        for i in range(round(4*frame_count)):
            send(closeup(int(i/frame_count*PERIOD+1e-6)%PERIOD,12,"Игровой темп"))
        for view, title in ((8,"Спереди"),(0,"Сбоку"),(20,"Сзади в три четверти"),(24,"Со спины"),
                            (16,"С другого бока"),(measured["worst_view"],"Ракурс наибольшего расхождения")):
            for i in range(round(4*frame_count)):
                send(closeup(int(i/(4*frame_count)*PERIOD+1e-6),view,title+"    ·    Замедление в 4 раза"))
        for start in range(0,cfg["directions"],8):
            for i in range(PERIOD):
                send(gallery(i,start))
        for i in range(round(cam["orbit_frames"]*FPS/cam["movie_fps"])):
            index = round(i*cam["movie_fps"]/FPS)
            phase = round(index*PERIOD*cam["orbit_cycles"]/cam["orbit_frames"])%PERIOD
            view = (cfg["front_index"]+round(index*32/cam["orbit_frames"]))%32
            page,d = layout("Жрец   /   Обзор на 360°","Замедление в 2 раза")
            labels(d,(28,778),("Игра   ·   Ближайший ракурс","3D-модель   ·   Плавный поворот"))
            for x,im in zip((28,778),(panel(source_file(cycle,phase,view),tile,scale,pixel=True),
                                      panel(rig/f"rendered/orbit/{index:04}.png",tile,scale,affine))):
                d.rectangle((x,116,x+729,779),fill=FIELD)
                page.paste(im,(x+125,116))
            d.text((28,804),f"Ракурс {view:02}    /    Фаза {phase:02}",font=font(21,True),fill=INK)
            d.text((1508,804),"Одна сетка    ·    Один атлас    ·    Один скелет",font=font(21),fill=MUTED,anchor="ra")
            send(page)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Movie encoding failed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cycle",type=Path)
    cli.add_argument("rig",type=Path)
    cli.add_argument("--ffmpeg",default="ffmpeg")
    args = cli.parse_args()
    cfg,cam,measured = metrics(args.cycle,args.rig)
    with TemporaryDirectory(dir=args.rig) as tmp:
        movie(args.cycle,args.rig,Path(tmp),cfg,cam,measured,args.ffmpeg)
        for file in Path(tmp).iterdir():
            file.replace(args.rig/file.name)
