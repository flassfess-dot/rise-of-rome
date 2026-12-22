"""Create a synchronized comparison directly from the three local regression fixtures."""
from pathlib import Path
import subprocess
import sys
import json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from PIL import Image, ImageDraw

from night_hull import native, render
from night_review import font
from night_worker import sha
from strata_batch.rig import Rig
from strata_batch.sources import OUT, ROOT, References, read


def review(key, folder, title, video):
    row = next(x for x in read(OUT/'inventory.json') if x['id']==key)
    ref = References(row)
    o = ref.orbit
    folders = [OUT/'jobs'/key/'001', folder]
    models, quality = [], []
    for path in folders:
        result = read(path/'result.json')
        if result['sha'] != sha(path/'model.glb') or result['source'] != row['sha256']:
            raise ValueError('Stale export')
        models.append(Rig(path/'model.glb').render_data())
        quality.append(result)
    worst, phase = quality[1]['worst']
    directions = list(dict.fromkeys([worst, (worst+1)%32, 0, 8, 16, 24]))[:4]
    lib = native(ROOT)
    data = {}
    def picture(d, k):
        a = ref.frame(d, k)
        images = [a]
        for xyz, f, uv, rgb in models:
            x = xyz[k] @ o.basis(d, ref.angle).T/o.meters_per_pixel
            x[:, :2] += o.anchor
            images.append(Image.fromarray(render(lib, x, f, uv, rgb, o.canvas_size)))
        return images
    for d in directions:
        data[d] = [picture(d,k) for k in range(ref.period)]
    # One common crop for the entire recording, preserving hotspot and scale.
    boxes = np.array([im.getbbox() for frames in data.values() for poses in frames for im in poses if im.getbbox()])
    x0, y0 = boxes[:, :2].min(0)
    x1, y1 = boxes[:, 2:].max(0)
    size = int(max(x1-x0, y1-y0))+12
    x, y = int(x1+x0)//2, int(y1+y0)//2
    box = (x-size//2, y-size//2, x-size//2+size, y-size//2+size)
    labels = ['Оригинал', 'До', 'После']
    output = OUT/'review_v2'
    output.mkdir(exist_ok=True)
    stills = []
    for k in range(ref.period):
        image = Image.new('RGB', (1600, 1080), '#141a21')
        draw = ImageDraw.Draw(image)
        draw.text((40, 25), title, font=font(35, True), fill='#f1f5f9')
        draw.text((1560, 32), f'Фаза {k+1:02} / {ref.period:02}', font=font(24, True), anchor='ra', fill='#dee8f4')
        for i, d in enumerate(directions):
            left = 238+i*335
            draw.text((left+165, 79), f'D{d:02}', font=font(23, True), fill='#9aafbf', anchor='ma')
            for j, im in enumerate(data[d][k]):
                top = 120+j*309
                draw.rounded_rectangle((left, top, left+325, top+301), radius=8, fill='#202935')
                tile = im.crop(box).resize((294,294), Image.Resampling.LANCZOS)
                image.paste(tile, (left+16,top+3), tile)
        for j, text in enumerate(labels):
            yy = 252+j*309
            draw.text((39, yy), text, font=font(28, True), fill='#8be4c1' if j==2 else '#f1f5f9')
            if j:
                score = quality[j-1]['mean']*100
                draw.text((40, yy+46), f'IoU {score:.2f}%', font=font(21), fill='#b7c8da')
        draw.text((40, 1047), 'Среднее по 32 ракурсам и всем фазам. Экспериментальные модели до приёмки.',
                  font=font(18), fill='#9eb3c5')
        if k==phase:
            image.save(output/(key+'.jpg'), quality=94)
        stills.append(image.tobytes())
    speed = max(2, round(row['check_ms']*.001*30*2))
    if ref.period==1:
        speed = 90
    for _ in range(1 if ref.period==1 else 2):
        for frame in stills:
            for __ in range(speed):
                video.write(frame)
        if ref.period>1:
            for __ in range(12):
                video.write(stills[-1])
    return dict(id=key, new=folder.relative_to(OUT).as_posix(), cameras=directions,
                phase_ms=row['check_ms'], video_frames_per_phase=speed, before=quality[0]['mean'],
                after=quality[1]['mean'], accepted=quality[1]['accepted'])


def movie(items):
    output = OUT/'review_v2'
    output.mkdir(exist_ok=True)
    cmd = ['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1600x1080',
           '-r','30','-i','-','-an','-c:v','libx264','-preset','veryfast','-threads','5','-crf','16',
           '-pix_fmt','yuv420p','-movflags','+faststart',str(output/'events.mp4')]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        entries = [review(k, path, title, encoder.stdin) for k, path, title in items]
        encoder.stdin.close()
        if encoder.wait():
            raise ValueError('Video encoding failed')
    (output/'video.json').write_text(json.dumps(entries, indent=2))


if __name__ == '__main__':
    items = [('u_all_axeman_attacka_x4','v4','strike','Топорщик   /   Удар'),
             ('u_all_longsword_deatha_x4','v3','landing','Мечник с длинным мечом   /   Падение'),
             ('u_all_phalanx_decaya_x4','v3','settle','Фаланга   /   Останки')]
    movie([(key, OUT/'probes'/version/key/profile, title) for key,version,profile,title in items])
