"""Publish the revised chassis, passengers or horses only after validating the exact reimports."""
import argparse
from hashlib import sha256
from zipfile import ZipFile,ZIP_DEFLATED

import numpy as np

from night_worker import save,sha,throttle
from refine_actor_roles import actors
from refine_action_bundle import checked
from refine_chariot_page import link
from refine_rim_delivery import percent
from refine_rim_movie import TITLES
from refine_silhouette_fit import read
from refine_source import output_folder


def proof(summary,body,rec,rig):
    frames=summary["summary"]
    if (frames["worse"] or frames["after"]["mean"]<=frames["before"]["mean"]
            or frames["after"]["mae"]>=frames["before"]["mae"]):
        raise ValueError("Check overlap and colour")
    if summary["rear"]:
        before,after=summary["rear"]
        if after["same"]!=45 or after["error"]>before["error"] or after["minimum"]<1:
            raise ValueError("Check the open rear view")
    tests=rig["proof"]
    if (tests["sampled"]!=5760 or tests["narrow"]!=17*tests["signals"]
            or (tests["signals"] and tests["minimum"]<=0)
            or body["samples"]!=721 or body["loop_px"]>.001
            or (body["narrow"] and body["minimum"]<=0)
            or rec["checks"]["checked"]!=91 or rec["checks"]["separation_error_px"]>.001):
        raise ValueError("Check clearance or the separate imports")


# Each stage has separate immutable reports. A repeat run may use new labels.
TEAMS={
    "chariot_archer":("herd_v1318","audit_v1319","canter_v1319","body_v1319",
            "stable_v1319","tracks_v1319","marks_v1319"),
    "chariot":("herd_v1315","audit_v1316","canter_v1316","body_v1316",
            "stable_v1316","tracks_v1313","marks_v1312"),
    "scythed_chariot":("herd_v1311","audit_v1312","canter_v1312","body_v1312",
            "stable_v1313","tracks_v1313","marks_v1312"),
}


def delivery(root,name,person=False,horse=False):
    def base(label):return output_folder(label,name)
    if horse:
        model,report,movie,dense,page,tracks,regions=map(base,TEAMS[name])
    elif person:
        archer=name=="chariot_archer"
        model=base("hands_v1303" if archer else "hands_v1298")
        report=base("tally_v1304" if archer else "tally_v1299")
        page=base("people_v1305")
        movie=base("film_v1304" if archer else "film_v1301")
        dense=base("dense_v1304" if archer else "dense_v1299")
    else:
        model=base("lining_v1285")
        report=base("audit_v1286")
        page=base("frames_v1287")
        movie=base("film_v1286")
        dense=base("check_v1286")
    rec=checked(model,"actors.json")
    src=base(rec["rig"])
    rig=checked(src,"result.json")
    review=checked(page,"review.json")
    film=checked(movie,"video.json")
    summary=checked(report,"audit.json")
    body=checked(dense,"dense.json")
    if not horse:regions=base("zones_v1304" if person else "gaps_v1288")
    zones=checked(regions,"regions.json")
    key=sha(model/"actors.json")
    if zones["source"]!=key or zones["phase"]!=summary["summary"]["after"]["phase"]:
        raise ValueError("Check error map")
    old=base(rec["previous"])
    if (any(item!=key for item in (summary["source"],film["model"],review["source"],body["model"]))
            or sha(old/"actors.json")!=rec["original"] or rec["original"]!=film["reference"]
            or sha(src/"result.json")!=rec["source"] or sha(movie/"video.json")!=review["video"]
            or len(film["decoded"])!=10 or max(film["decoded"])>4.):
        raise ValueError("Check lineage or film")
    detail="horse" if horse else "person" if person else "wood"
    kind="team" if horse else detail
    if (bool(rec.get("person"))!=person or bool(rec.get("horse"))!=horse or any(c["kind"]!=kind for c in film["chapters"])
            or summary[detail][1]["mean"]>=summary[detail][0]["mean"]):
        raise ValueError("Check region of interest")
    proof(summary,body,rec,rig)
    files=[k+".glb" for k in (*actors(name),"assembly")]
    for file in files:
        issues=read(model/(file[:-4]+".validation.json"))["issues"]
        if issues["numWarnings"] or issues["numErrors"]:raise ValueError("glTF validation")
    for file in (files[1 if horse else 0],files[1 if person else 2]):
        if sha(old/file)!=sha(model/file):raise ValueError("Changed "+file)
    scores=np.load(report/"scores.npz")["values"]
    if scores.shape!=(32,45,2,3) or not np.isfinite(scores).all():raise ValueError("Invalid scores")
    paths={file:model/file for file in files}
    paths.update({"audit.json":report/"audit.json","scores.npz":report/"scores.npz",
                  "contacts.json":src/"result.json","blender.json":dense/"dense.json",
                  "actors.json":model/"actors.json","regions.png":regions/"regions.png",
                  "regions.json":regions/"regions.json","zones.npz":regions/"zones.npz"})
    if horse:
        if rig["proof"]["signals"] and rig["proof"]["minimum"]<=.015:
            raise ValueError("Check clearance at Blender precision")
        match=checked(tracks,"proof.json")
        if match["source"]!=key:raise ValueError("Check movement")
        paths["tracks.json"]=tracks/"proof.json"
    note=(TITLES[name]+"\n\nОткройте assembly.glb или импортируйте вместе "+", ".join(files[:3])+
          ". У объектов общие координаты и общий отсчёт времени.\n"
          "Когда возница скрыт, используйте отдельную модель кузова. На полу в общей сцене есть тень от ног.\n"
          "Сравнение с игровыми кадрами выполнено по базовому цвету без дополнительного освещения. "
          "Совпадение силуэта измерено на тех же 32 ракурсах и 45 фазах, по которым подгоняли модель. "
          "В таблице scores.npz у массива values оси идут в порядке ракурс, фаза, версия до или после, "
          "затем три метрики — IoU, IoU нижней трети, средняя абсолютная ошибка RGB.\n"
          "На карте красным показаны пиксели спрайта вне модели, зелёным выступы модели. "
          "В regions.json пропуски отнесены к ближайшему краю модели, это приблизительная оценка.\n")
    archive=root/(name+".zip")
    with ZipFile(archive,"x",compression=ZIP_DEFLATED,compresslevel=2) as z:
        for entry,path in paths.items():z.write(path,entry)
        z.writestr("README.txt",note.encode("utf-8-sig"))
    with ZipFile(archive) as z:
        for entry,path in paths.items():
            if sha256(z.read(entry)).hexdigest()!=sha(path):raise ValueError("Corrupt "+entry)
    print(name,archive.stat().st_size,summary["summary"]["after"]["mean"],flush=True)
    return dict(name=name,title=TITLES[name],page=link(page/"index.html"),regions=link(regions/"regions.png"),
                video=link(movie/"models.mp4"),poster=link(movie/film["chapters"][0]["poster"]),zip=archive.name,
                scene=link(model/"assembly.glb"),summary=summary["summary"],**{detail:summary[detail]},
                sha256=sha(archive),model=key)


def description(row):
    summary=row["summary"]
    a,b=summary["before"],summary["after"]
    colours=f"{a['mae']:.2f} → {b['mae']:.2f}".replace(".",",")
    return f"""<section>
<h2>{row['title']}</h2>
<p>Совпадение силуэта &nbsp; <b>{percent(a['mean'])} → {percent(b['mean'])}</b>
 &nbsp; · &nbsp; Ошибка RGB &nbsp; <b>{colours}</b></p>
<nav><a class="focus" href="{row['page']}">Сравнить в 32 ракурсах</a>
<a href="{row['video']}">Открыть MP4</a><a href="{row['regions']}">Карта расхождений</a>
<a href="{row['scene']}" download>Сборка GLB</a><a href="{row['zip']}" download>Отдельные модели и сборка ZIP</a></nav>
<video controls playsinline preload="none" poster="{row['poster']}" src="{row['video']}"></video>
<p>Силуэт стал точнее в {summary['better']} кадрах из 1 440. Минимум после правки составил {percent(b['lowest'])} на D{b['view']:02}, фаза {b['phase']} из 45.</p>
</section>"""


def release(root,person=False,horse=False):
    root.mkdir(exist_ok=False,parents=True)
    rows=[delivery(root,n,person,horse) for n in TITLES]
    title="Колесницы · Движение фигур" if person else "Колесницы · Рама и кузов"
    isolated="фигура отдельно" if person else "пустой кузов"
    history=""
    if horse:
        title="Колесницы · Круп и задние ноги"
        isolated="кони без колесницы"
        prev=link(output_folder("riders_v1306","review")/"index.html")
        history=f'<a href="{prev}">Предыдущая правка фигур</a>'
    rider=output_folder("rider_v1321" if horse else "rider_v1260","chariot_archer")
    record=checked(rider,"video.json")
    if len(record["decoded"])!=15:raise ValueError("Check reference video")
    feature=""
    if horse:
        unit=next(row for row in rows if row["name"]=="chariot_archer")
        if (record["model"]!=unit["model"] or max(record["decoded"])>4. or
                record["reference"]!=sha(output_folder("actors_v1191","chariot_archer")/"actors.json")):
            raise ValueError("Check the registered cavalry comparison")
        feature=f"""<section><h2>Как изменились круп и задние ноги</h2>
<p>Первые 21 секунду сравните коня тяжёлого всадника в игре, прежнюю модель, нового коня и готовую сборку.
Затем слева появится исходная колесница из игры. У всадника 30 фаз за цикл, у колесницы 45.</p>
<video controls playsinline preload="none" poster="{link(rider/'donor_20.png')}" src="{link(rider/'models.mp4')}"></video></section>"""
    page=f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
*{{box-sizing:border-box}} body{{margin:0 auto;width:min(94%,1220px);background:#0d1620;color:#f1f5fb;font:17px/1.48 system-ui,sans-serif}}
header,section{{margin:1.6em 0}}h1,h2,p{{margin:.4em 0}}h1{{line-height:1.1}}p{{color:#bbcadc}}b{{color:#6edeca}}
section{{padding-top:1.2em;border-top:1px solid #35495c}}
nav{{display:flex;gap:.6em;flex-wrap:wrap;margin:.6em 0}}
a{{color:#c6e7ff}}nav a{{padding:.42em .82em;text-decoration:none;background:#203549;border-radius:.5em}}
nav a:hover{{background:#2e506e}}.focus{{background:#184540;color:#8efbe0}}
video{{display:block;border-radius:12px;width:100%;margin:1em 0;aspect-ratio:16/9}}
</style></head>
<body><header><h1>{title}</h1>
<p>В трёх роликах по отдельным моделям слева направо идут игровой кадр, прежняя сборка, новая и {isolated}. Внизу один и тот же участок крупнее. В интерактивном просмотре можно отключить коня, кузов или возницу.</p>
<nav><a href="{link(output_folder('horse_v1234','chariot_archer')/'index.html')}">Круп и задние ноги до и после переноса</a>
<a href="{link(rider/'models.mp4')}">Как использован конь тяжёлого всадника</a>{history}</nav>
</header>
{feature}
{''.join(description(row) for row in rows)}
<footer><p>Для замеров использованы все 32 ракурса и 45 фаз, по которым подгоняли модель. Силуэт измерен как площадь пересечения масок, делённая на площадь их объединения. Ошибка RGB считается по общим пикселям без внешнего света, по шкале от 0 до 255. Эти оценки не проверяют скрытые поверхности и анатомию.</p></footer></body></html>"""
    (root/"index.html").write_text(page,encoding="utf-8")
    save(root/"index.json",dict(rider=sha(rider/"video.json"),units=rows,files={f.name:sha(f) for f in root.iterdir()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dest")
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--person",action="store_true")
    group.add_argument("--horse",action="store_true")
    args=parser.parse_args()
    throttle(2)
    release(output_folder(args.dest,"review"),args.person,args.horse)