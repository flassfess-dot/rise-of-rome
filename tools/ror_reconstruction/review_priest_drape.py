"""Compare the registered game sprites and two independently imported priest rigs."""
import argparse
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from measure_cycle import iou, native_projection
from priest_align import PERIOD, source_file
from reconstruct_cycle import sha256, write_json
from review_priest import (COLUMNS, FIELD, FPS, INK, MUTED, PAPER, SIZE, TEAL,
                           font, metrics, panel, read)
from rig_gltf import read_mesh, read_glb, accessor
from rig_weights import joint_frames


def stretch(rig, outer):
    """Measure peak principal stretch, weighted by bind surface area, over a walk."""
    tree, buf = read_glb(rig/"priest-rig.glb")
    pos, _, tri, uv, _ = read_mesh(rig/"priest-rig.glb")
    pos = pos.astype(np.float64)
    attrs = tree["meshes"][0]["primitives"][0]["attributes"]
    ids = accessor(tree, buf, attrs["JOINTS_0"])
    w = accessor(tree, buf, attrs["WEIGHTS_0"]).astype(float)
    rotations, offsets = joint_frames(tree, buf)
    x, _, z = pos[tri].mean(axis=1).T
    # Keep the same height interval and remove the staff. The new robe
    # also has a dark inner lining and shins with their own UV patches.
    pick = (z > .18) & (z < .74) & (x > -.315)
    if outer:
        u, v = uv[tri].mean(axis=1).T
        pick &= (u > .50) & (v < .89)
    selected = tri[pick]

    def edges(v):
        a,b,c = v[selected].transpose(1,0,2)
        return np.stack((b-a, c-a),axis=2)

    ref = edges(pos)
    area = np.linalg.norm(np.cross(ref[:,:,0], ref[:,:,1]),axis=1)*.5
    basis = np.linalg.pinv(ref)
    ratios = []
    for r,o in zip(rotations[:PERIOD],offsets[:PERIOD]):
        posed = ((np.einsum("vkij,vj->vki",r[ids],pos)+o[ids])*w[:,:,None]).sum(1)
        jac = edges(posed) @ basis
        ratios.append(np.linalg.svd(jac,compute_uv=False)[:,0])
    values = np.asarray(ratios).ravel()
    weight = np.tile(area,len(ratios))
    order = np.argsort(values)
    q = np.cumsum(weight[order])/weight.sum()
    return dict(triangles=len(area), phases=len(ratios), reference_area_m2=float(area.sum()),
                p95=float(np.interp(.95,q,values[order])),
                over_2=float(weight[values>2].sum()/weight.sum()))


def side_iou(cycle, rig, cfg, cam):
    size, affine = native_projection(cfg,cam)
    results = {}
    for view in (0,16):
        scores = []
        for phase in range(PERIOD):
            with Image.open(source_file(cycle,phase,view)) as im:
                a = np.asarray(im.getchannel("A"))>127
            with Image.open(rig/f"rendered/{phase:02}/{view:02}.png") as im:
                alpha = im.getchannel("A").transform(size,Image.Transform.AFFINE,
                                                    affine, Image.Resampling.BILINEAR)
                b = np.asarray(alpha)>127
            scores.append(iou(a[116:],b[116:]))
        results[str(view)] = float(np.mean(scores))
    return results


def compare(cycle, before, after):
    prior = read(before/"registered.json")
    original = read(before/"rendered/render.json")
    digest = sha256(before/"priest-rig.glb")
    if (original["model_sha256"] != digest or prior["glb_sha256"] != digest or
            read(after/"fit.json")["source_sha256"] != digest):
        raise ValueError("The original export, its renders and the parent rig must agree")
    audit = read(after/"geometry.json")
    if audit["samples_with_crossings"] or audit["samples"] < PERIOD * 16:
        raise ValueError("Resolve crossings and run the complete subframe test first")
    cfg, cam, current = metrics(cycle,after)
    if current["clipped"]:
        raise ValueError("Check clipping on the source camera")
    for key in ("frames","frame_ms","elevation","orbit_frames","movie_fps","orbit_cycles","sampled_phases",
                "width","height","center_m","character_height_m","ortho_scale_m","directions"):
        if original[key]!=cam[key]:
            raise ValueError(f"Different camera or action setup at {key}")
    result = {}
    for label, rig, info, camera in (("before",before,prior,original),("after",after,current,cam)):
        measured = {k: info[k] for k in ("glb_sha256","mean_unique_iou","lower_image_iou","worst_view",
                                         "worst_phase","worst_iou","clipped")}
        measured["stretch"] = stretch(rig,label=="after")
        measured["side_lower_iou"] = side_iou(cycle,rig,cfg,camera)
        result[label] = measured
    print(result,flush=True)
    write_json(after/"drape.json",result)
    return cfg, original, cam, prior["worst_view"], (current["worst_phase"],current["worst_view"])


def movie(cycle, before, after, folder, cfg, original, cam, worst, deviation, ffmpeg):
    transforms = [native_projection(cfg,c)[1] for c in (original,cam)]
    titles = ("Оригинал  ·  игра","До правки","После правки")
    tile = (480,664)

    def layout(title,note):
        page = Image.new("RGB",SIZE,PAPER)
        d = ImageDraw.Draw(page)
        d.text((26,13),title,font=font(36,True),fill=INK)
        d.text((1508,24),note,font=font(23),fill=MUTED,anchor="ra")
        return page,d

    def labels(d, columns, titles):
        for j,(x,title) in enumerate(zip(columns,titles)):
            d.text((x,72),title,font=font(24,True),fill=TEAL if j==2 else INK)

    def triplet(phase,view,dim,scale,orbit=None):
        path = f"{phase:02}/{view:02}.png" if orbit is None else f"orbit/{orbit:04}.png"
        yield panel(source_file(cycle,phase,view),dim,scale,pixel=True)
        for folder,affine in zip((before,after),transforms):
            yield panel(folder/"rendered"/path,dim,scale,affine)

    @lru_cache(maxsize=42)
    def fixed(phase,view,detail):
        if detail:
            return tuple(im.crop((0,222,480,886)) for im in triplet(phase,view,(480,886),4.12))
        return tuple(triplet(phase,view,tile,2.8))

    def closeup(phase,view,note,detail=False,orbit=None):
        title = "Ряса жреца   /   Шаг в профиль" if detail else "Жрец   /   Цикл ходьбы"
        page,d = layout(title if orbit is None else "Жрец   /   Обзор на 360°",note)
        labels(d,COLUMNS,titles if orbit is None else ("Игра  ·  ближайший ракурс",*titles[1:]))
        group = (fixed(phase,view,detail) if orbit is None else
                 triplet(phase,view,tile,2.8,orbit))
        for x,image in zip(COLUMNS,group):
            page.paste(image,(x,116))
        d.text((28,804),f"Ракурс {view:02}    /    Фаза {phase:02}",font=font(21,True),fill=INK)
        for j in range(PERIOD):
            x = 340 + j*20
            d.rounded_rectangle((x,815,x+16,824),radius=3,fill=TEAL if j<=phase else (196,211,208))
        d.text((1508,805),"40 фаз    ·    32 ракурса",font=font(20),fill=MUTED,anchor="ra")
        return page

    def gallery(phase,first):
        page,d = layout("Жрец   /   Все направления",f"Ракурсы {first:02}–{first+3:02}    ·    Замедление в 2,5 раза")
        for j in range(4):
            view = first+j
            x,y = 28+(j%2)*750, 78+(j//2)*387
            dim = (240,338)
            for k,im in enumerate(triplet(phase,view,dim,1.43)):
                title = (f"{view:02}    Игра","До","После")[k]
                d.text((x+244*k,y),title,font=font(20,True),fill=TEAL if k==2 else INK)
                page.paste(im,(x+244*k,y+32))
        return page

    closeup(5,16,"Широкий шаг",True).save(folder/"priest-drape-comparison.png")
    # Keep both profiles and the largest complete-silhouette discrepancy
    # available at full size for inspection outside the movie.
    sheet = Image.new("RGB",(SIZE[0],1538),PAPER)
    pen = ImageDraw.Draw(sheet)
    pen.text((26,14),"Ряса жреца   /   Проверка силуэта",font=font(36,True),fill=INK)
    labels(pen,COLUMNS,titles)
    for k,(phase,view,note) in enumerate(((20,0,"Широкий шаг"),(5,16,"Отрыв пятки"),
                                          (*deviation,"Наибольшее расхождение силуэта после правки"))):
        y = 116+470*k
        for x,im in zip(COLUMNS,fixed(phase,view,True)):
            sheet.paste(im.crop((0,195,480,598)),(x,y))
        msg = f"Ракурс {view:02}    /    Фаза {phase:02}       ·       {note}"
        pen.text((28,y+415),msg,font=font(21,True),fill=INK)
    sheet.save(folder/"priest-drape-detail.png")
    cmd = [ffmpeg,"-v","error","-f","rawvideo","-pix_fmt","rgb24","-s","1536x864","-r",str(FPS),
           "-i","-","-an","-c:v","libx264","-threads","5","-crf","16","-preset","fast",
           "-pix_fmt","yuv420p","-movflags","+faststart",str(folder/"priest-drape-comparison.mp4")]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        def send(page):
            encoder.stdin.write(page.tobytes())
        frame_count = FPS*PERIOD*cam["frame_ms"]/1000
        for i in range(round(4*frame_count)):
            send(closeup(int(i/frame_count*PERIOD+1e-6)%PERIOD,12,"Игровой темп"))
        for view in (0,16):
            n = round(6*frame_count)
            for i in range(n):
                send(closeup(i*PERIOD//n,view,"Замедление в 6 раз",True))
        for view, title in ((8,"Спереди"),(0,"Сбоку"),(20,"Сзади в три четверти"),(24,"Со спины"),
                            (16,"С другого бока"),(worst,"Контрольный ракурс")):
            n = round(4*frame_count)
            for i in range(n):
                send(closeup(i*PERIOD//n,view,title+"    ·    Замедление в 4 раза"))
        for start in range(0,cfg["directions"],4):
            for i in range(PERIOD):
                send(gallery(i,start))
        for i in range(round(cam["orbit_frames"]*FPS/cam["movie_fps"])):
            index = round(i*cam["movie_fps"]/FPS)
            phase = round(index*PERIOD*cam["orbit_cycles"]/cam["orbit_frames"])%PERIOD
            view = (cfg["front_index"]+round(index*32/cam["orbit_frames"]))%32
            send(closeup(phase,view,"Замедление в 2 раза",orbit=index))
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Movie encoding failed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cycle",type=Path)
    cli.add_argument("before",type=Path)
    cli.add_argument("after",type=Path)
    cli.add_argument("--ffmpeg",default="ffmpeg")
    args = cli.parse_args()
    settings = compare(args.cycle,args.before,args.after)
    with TemporaryDirectory(dir=args.after) as tmp:
        movie(args.cycle,args.before,args.after,Path(tmp),*settings,args.ffmpeg)
        for file in Path(tmp).iterdir():
            file.replace(args.after/file.name)
