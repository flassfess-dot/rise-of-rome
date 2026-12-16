"""Cross-check and pack three standalone chariot sets plus a local comparison page."""
import argparse
from hashlib import sha256
from zipfile import ZipFile,ZIP_DEFLATED

import numpy as np

from night_worker import save,sha,throttle
from refine_actor_roles import actors
from refine_action_bundle import checked
from refine_chariot_page import link
from refine_rim_movie import TITLES
from refine_silhouette_fit import read
from refine_source import output_folder
from rig_gltf import read_glb,accessor


def delivery(root,name):
    pair=name=="scythed_chariot"
    def base(label):return output_folder(label,name)
    model=base("aligned_v1253" if pair else "rolling_v1249")
    metal=base("metal_v1259")
    proof=base("measures_v1253" if pair else "measures_v1250")
    dense=base("dense_v1253" if pair else "dense_v1250")
    close=base("close_v1253" if pair else "close_v1251")
    studio=base("studio_v1259")
    video=base("reel_v1254")
    page=base("wheels_v1255")
    rec=checked(model,"actors.json")
    finish=checked(metal,"actors.json")
    summary=checked(proof,"audit.json")
    film=checked(video,"video.json")
    review=checked(page,"review.json")
    body=checked(dense,"dense.json")
    verify=checked(close,"audit.json")
    lights=read(studio/"wheels.json")
    key=sha(model/"actors.json")
    if (any(item!=key for item in (summary["source"],film["model"],review["source"],body["model"],finish["physical"]))
            or verify["source"]!=rec["source"] or verify["sampled"]!=5760 or verify["wheel_hits"]
            or body["samples"]!=721 or body["loop_px"]>.001 or lights["source"]!=sha(metal/"assembly.glb")
            or lights["image"]!=sha(studio/"wheels.png") or len(film["decoded"])!=10
            or finish["checks"]["checked"]!=91 or finish["pose_error"]>.0003):
        raise ValueError("Check pose and material certificates")
    files=[k+".glb" for k in (*actors(name),"assembly")]
    for path in (model,metal):
        for file in files:
            issues=read(path/(file[:-4]+".validation.json"))["issues"]
            if issues["numWarnings"] or issues["numErrors"]:raise ValueError("glTF validation")
    for file in (files[0],files[2]):
        if sha(metal/file)!=sha(model/file):raise ValueError("Replaced actor")
    # Prove the material variant leaves the verified animation intact. No
    # assumption that a match of the 45 Blender keys proves interpolation.
    a,b=read_glb(model/"chariot.glb")
    t,raw=read_glb(metal/"chariot.glb")
    if any(a[k]!=t[k] for k in ("skins","nodes","animations")):raise ValueError("Changed rig")
    for i in range(len(a["accessors"])):
        if not np.array_equal(accessor(a,b,i),accessor(t,raw,i)):raise ValueError("Changed stream")
    paths={file:metal/file for file in files}
    paths.update({"base/"+file:model/file for file in ("chariot.glb","assembly.glb")})
    paths["material.png"]=studio/"wheels.png"
    paths["audit.json"]=proof/"audit.json"
    paths["scores.npz"]=proof/"scores.npz"
    paths["blender.json"]=dense/"dense.json"
    paths["contacts.json"]=close/"audit.json"
    archive=root/(name+".zip")
    note=(TITLES[name]+"\n\nОткройте assembly.glb или импортируйте вместе "+", ".join(files[:3])+
          ". У всех объектов общие координаты и общий отсчёт времени.\n"
          "В основной версии колёса реагируют на свет. В папке base лежат варианты из видео с прежними параметрами материала. "
          "У коней и возницы файл один для обеих версий.\n"
          "Сравнение с игровыми кадрами выполнено по базовому цвету без дополнительного освещения. "
          "В material.png показан рендер в Blender с двумя направлениями света.\n")
    with ZipFile(archive,"x",compression=ZIP_DEFLATED,compresslevel=2) as z:
        for entry,path in paths.items():z.write(path,entry)
        z.writestr("README.txt",note.encode("utf-8-sig"))
    with ZipFile(archive) as z:
        for entry,path in paths.items():
            if sha256(z.read(entry)).hexdigest()!=sha(path):raise ValueError("Corrupt "+entry)
    print(name,archive.stat().st_size,summary["summary"]["after"]["mean"],flush=True)
    return dict(name=name,title=TITLES[name],studio=link(studio/"wheels.png"),page=link(page/"index.html"),
                video=link(video/"models.mp4"),poster=link(video/"wheel_00.png"),zip=archive.name,
                scene=link(metal/"assembly.glb"),summary=summary["summary"],rims=summary["rims"],
                sha256=sha(archive),model=key,physical=sha(metal/"actors.json"))


def percent(n):
    return f"{100*n:.2f}%".replace(".",",")


def description(row):
    summary=row["summary"]
    old,new=[percent(summary[side]["mean"]) for side in ("before","after")]
    return f"""<section>
<h2>{row['title']}</h2>
<p>Совпадение силуэта до и после правки колёс &nbsp; <b>{old} → {new}</b></p>
<a href="{row['page']}"><img alt="Оригинал, до и после, отдельно кузов" src="{row['poster']}"></a>
<nav><a class="focus" href="{row['page']}">Сравнить в 32 ракурсах</a>
<a href="{row['video']}">Видео колёс</a><a href="{row['studio']}">Свет в Blender</a>
<a href="{row['scene']}" download>Сборка GLB</a><a href="{row['zip']}" download>Все файлы ZIP</a></nav>
<p>Лучше в {summary['better']} кадрах, хуже в {summary['worse']}. Самое низкое совпадение после правки на D{summary['after']['view']:02}, фаза {summary['after']['phase']} из 45.</p>
</section>"""


def release(root):
    root.mkdir(exist_ok=False,parents=True)
    rows=[delivery(root,n) for n in TITLES]
    rider=output_folder("rider_v1260","chariot_archer")
    record=checked(rider,"video.json")
    if record["model"]!=rows[0]["model"] or len(record["decoded"])!=15:raise ValueError("Check reference video")
    page=f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Колесницы · Сравнение с игрой</title>
<style>
*{{box-sizing:border-box}} body{{margin:0 auto;width:min(94%,1220px);background:#0d1620;color:#f1f5fb;font:17px/1.48 system-ui,sans-serif}}
header,section{{margin:1.6em 0}}h1,h2,p{{margin:.4em 0}}h1{{line-height:1.1}}p{{color:#bbcadc}}b{{color:#6edeca}}
section{{padding-top:1.2em;border-top:1px solid #35495c}}
nav{{display:flex;gap:.6em;flex-wrap:wrap;margin:.6em 0}}
a{{color:#c6e7ff}}nav a{{padding:.42em .82em;text-decoration:none;background:#203549;border-radius:.5em}}
nav a:hover{{background:#2e506e}}.focus{{background:#184540;color:#8efbe0}}
video,img{{display:block;border-radius:12px;width:100%;margin:1em 0;aspect-ratio:16/9}}
</style></head>
<body><header><h1>Кони и колесницы</h1>
<p>В первых 21 секундах показан конь тяжёлой кавалерии рядом с прежней и новой моделями. Дальше идёт сравнение двух сборок с игровыми кадрами колесницы.</p>
<video controls playsinline preload="metadata" poster="{link(rider/'donor_24.png')}" src="{link(rider/'models.mp4')}"></video>
<nav><a class="focus" href="{link(output_folder('horse_v1234','chariot_archer')/'index.html')}">Сравнить коня до и после переноса</a>
<a href="{link(rider/'models.mp4')}">Открыть MP4</a></nav>
<p>В видео и в интерактивных видах показан исходный цвет моделей без внешнего света. В GLB для Blender добавлены параметры отражения металла. В ZIP есть обе версии и отдельные объекты.</p>
</header>
{''.join(description(row) for row in rows)}
<footer><p>В каждой строке учтены 32 ракурса и 45 фаз. Силуэт измерен как площадь пересечения масок, делённая на площадь их объединения. Те же виды использованы при подгонке. Скрытые поверхности и точность цвета этот процент не описывает.</p></footer></body></html>"""
    (root/"index.html").write_text(page,encoding="utf-8")
    save(root/"index.json",dict(rider=sha(rider/"video.json"),units=rows,files={f.name:sha(f) for f in root.iterdir()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dest")
    args=parser.parse_args()
    throttle(2)
    release(output_folder(args.dest,"review"))