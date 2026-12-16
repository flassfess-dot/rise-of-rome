"""Audit the new horse topology and report both the latest step and the complete horse pass."""
import argparse
from hashlib import sha256
from zipfile import ZipFile,ZIP_DEFLATED

import numpy as np
import trimesh

from night_worker import save,sha,throttle
from refine_actor_roles import actors
from refine_action_bundle import checked
from refine_chariot_page import link
from refine_rim_delivery import percent
from refine_rim_movie import TITLES
from refine_silhouette_fit import read
from refine_silhouette_publish import evaluate
from refine_source import output_folder
from refine_steed_join import comp,speed
from refine_wood_delivery import TEAMS,proof


def sequence(previous,current):
    if (previous.shape!=(32,45,2,3) or current.shape!=previous.shape or
            not np.array_equal(previous[:,:,1],current[:,:,0])):
        raise ValueError("Check prior frames")
    history=np.concatenate((previous,current[:,:,1:]),2)
    return history,evaluate(history[:,:,[0,2]])


def topology(root,model,rig):
    labels=np.load(root/"standing.npz")["roles"]
    with np.load(root/"surface.npz") as data:faces=data["f"]
    ids,tip=comp(labels,faces)
    if len(tip) or len(ids)!=int((labels=="Horse").sum()):raise ValueError("Disconnected plume")
    tri=np.searchsorted(ids,faces[labels[faces[:,0]]=="Horse"])
    v=np.load(root/"correction.npz")["base"]
    mesh=trimesh.Trimesh(v[ids],tri,process=False)
    if not mesh.is_volume or not np.array_equal(faces[-6:],rig["bridge"]):raise ValueError("Check junction")
    observed=speed(np.load(model/"blender.npy"),rig["tip"])
    if abs(observed["speed"]-rig["after"]["speed"])>.002:raise ValueError("Check imported tip speed")
    return dict(vertices=len(ids),faces=len(tri),components=1,plume=observed)


def package(out,name):
    def folder(k):return output_folder(k,name)
    model,report,film,body,viewer,tracks,regions=map(folder,(
        "roan_v1337","trot_v1338","parade_v1338","sweep_v1338","review_v1339","logs_v1338","faults_v1340"))
    original,earlier=map(folder,TEAMS[name][:2])
    old=checked(earlier,"audit.json")
    rec=checked(model,"actors.json")
    root=folder(rec["rig"])
    rig=checked(root,"result.json")
    summary=checked(report,"audit.json")
    movie=checked(film,"video.json")
    dense=checked(body,"dense.json")
    page=checked(viewer,"review.json")
    track=checked(tracks,"proof.json")
    zones=checked(regions,"regions.json")
    key=sha(model/"actors.json")
    ref=sha(original/"actors.json")
    if (rec["source"]!=sha(root/"result.json") or sha(film/"video.json")!=page["video"]
            or any(t!=key for t in (summary["source"],movie["model"],dense["model"],page["source"],
                                   track["source"],zones["source"]))
            or any(t!=ref for t in (movie["reference"],old["source"],rec["original"]))):
        raise ValueError("Source mismatch")
    if (len(movie["chapters"])!=10 or len(movie["decoded"])!=10 or max(movie["decoded"])>4.
            or rec["protected"]!=0. or zones["phase"]!=summary["summary"]["after"]["phase"]
            or track["ground"]["Horse"]["support_shift"]!=0.):
        raise ValueError("Check playback, protection or regional reference")
    if name=="chariot_archer" and (track["fixed_rear"]!=8885 or not rec["colour"]["fit"]["markings"]):
        raise ValueError("Check transferred rear and coat")
    files=[s+".glb" for s in (*actors(name),"assembly")]
    for item in files:
        status=read(model/(item[:-4]+".validation.json"))["issues"]
        if status["numErrors"] or status["numWarnings"]:raise ValueError("Check "+item)
    for item in files[1:3]:
        if sha(original/item)!=sha(model/item):raise ValueError("Changed "+item)
    prev=np.load(earlier/"scores.npz")["values"]
    values=np.load(report/"scores.npz")["values"]
    _,total=sequence(prev,values)
    step=evaluate(values)
    # The complete horse pass retains the previous strict no-loss test.
    # Report every individual regression of the topology change as well.
    proof(dict(summary=total,rear=summary["rear"]),dense,rec,rig)
    if (step!=summary["summary"] or step["after"]["mean"]<=step["before"]["mean"]
            or step["after"]["lowest"]<step["before"]["lowest"] or step["after"]["mae"]>=step["before"]["mae"]
            or summary["horse"][1]["mean"]>=summary["horse"][0]["mean"]):
        raise ValueError("Unexpected silhouette or colour change")
    mesh=topology(root,model,rig)
    cases=np.argwhere(values[:,:,1,0]<values[:,:,0,0])
    losses=[dict(view=int(d),phase=int(t)+1,delta=float(values[d,t,1,0]-values[d,t,0,0])) for d,t in cases]
    stats=out/(name+".json")
    save(stats,dict(model=key,previous=ref,mesh=mesh,step=step,complete=total,regressions=losses))
    paths={item:model/item for item in files}
    paths.update({"audit.json":report/"audit.json","scores.npz":report/"scores.npz",
                  "registered.npz":earlier/"scores.npz","contacts.json":root/"result.json",
                  "blender.json":body/"dense.json","actors.json":model/"actors.json","regions.png":regions/"regions.png",
                  "regions.json":regions/"regions.json","tracks.json":tracks/"proof.json","comparison.json":stats})
    note=(TITLES[name]+"\n\nОткройте assembly.glb или импортируйте вместе "+", ".join(files[:3])+
          ". В сборке у пола есть тень от ног человека. При отключении фигуры используйте отдельный кузов.\n"
          "Сравнение с игровыми кадрами выполнено по базовому цвету без дополнительного света. "
          "Метрика IoU относится к видимому контуру всей сборки.\n"
          "В файлах registered.npz и scores.npz у массива values оси идут в порядке ракурс, фаза, версия до или после, "
          "затем три метрики — IoU, IoU нижней трети, средняя абсолютная ошибка RGB. Первый файл измеряет "
          "предыдущую правку движения, второй — текущее изменение. В comparison.json указаны оба результата и "
          "все ухудшения силуэта после последней правки. Фазы в этом отчёте нумеруются с единицы.\n")
    archive=out/(name+".zip")
    with ZipFile(archive,"x",compression=ZIP_DEFLATED,compresslevel=2) as z:
        for entry,path in paths.items():z.write(path,entry)
        z.writestr("README.txt",note.encode("utf-8-sig"))
    with ZipFile(archive) as z:
        for entry,path in paths.items():
            if sha256(z.read(entry)).hexdigest()!=sha(path):raise ValueError("Corrupt "+entry)
    print(name,step,total["worse"],mesh,flush=True)
    return dict(name=name,title=TITLES[name],page=link(viewer/"index.html"),regions=link(regions/"regions.png"),
                video=link(film/"models.mp4"),poster=link(film/movie["chapters"][1]["poster"]),zip=archive.name,
                scene=link(model/"assembly.glb"),horse=link(model/"horse.glb"),summary=step,complete=total,
                report=stats.name,sha256=sha(archive),model=key)


def description(row):
    summary=row["summary"]
    a,b=summary["before"],summary["after"]
    colours=f"{a['mae']:.2f} → {b['mae']:.2f}".replace(".",",")
    detail=("На крупе использован рисунок шерсти коня всадника. Попробуйте D16 и D20 в режиме «Круп коня»."
            if row["name"]=="chariot_archer" else
            "Для сравнения пера откройте «Голова и плюмаж», ракурс D00, фазы 31–37. Переключите «До» и «После».")
    return f"""<section>
<h2>{row['title']}</h2>
<p>{detail}</p>
<nav><a class="focus" href="{row['page']}">Сравнить в 32 ракурсах</a>
<a href="{row['video']}">Открыть MP4</a><a href="{row['regions']}">Карта расхождений</a>
<a href="{row['horse']}" download>Конь GLB</a><a href="{row['scene']}" download>Сборка GLB</a>
<a href="{row['zip']}" download>Модели и проверки ZIP</a></nav>
<video controls playsinline preload="none" poster="{row['poster']}" src="{row['video']}"></video>
<p>Совпадение силуэта &nbsp; <b>{percent(a['mean'])} → {percent(b['mean'])}</b>
 &nbsp; · &nbsp; Ошибка RGB &nbsp; <b>{colours}</b></p>
<p>Из 1 440 кадров силуэт стал точнее в {summary['better']}, хуже в {summary['worse']}.
Минимум после правки составил {percent(b['lowest'])} на D{b['view']:02}, фаза {b['phase']} из 45.
<a href="{row['report']}">Отчёт по кадрам с ухудшениями</a></p>
</section>"""


def release(root):
    root.mkdir(exist_ok=False,parents=True)
    rows=[package(root,n) for n in ("chariot_archer","chariot")]
    title="Кони колесниц · Шерсть и движение плюмажа"
    rider=output_folder("donor_v1339","chariot_archer")
    record=checked(rider,"video.json")
    if (len(record["decoded"])!=15 or record["model"]!=rows[0]["model"] or max(record["decoded"])>4. or
            record["reference"]!=sha(output_folder("actors_v1191","chariot_archer")/"actors.json")):
        raise ValueError("Check the registered cavalry comparison")
    feature=f"""<section><h2>Круп и задние ноги коня лучника</h2>
<p>Первые 21 секунду сравните коня тяжёлого всадника в игре, модель до переноса, нового коня и готовую сборку.
Затем слева появится исходная колесница из игры. У всадника 30 фаз за цикл, у колесницы 45.</p>
<video controls playsinline preload="none" poster="{link(rider/'donor_20.png')}" src="{link(rider/'models.mp4')}"></video>
<p>Хвост в некоторых ракурсах перекрывает заднюю ногу. В последних двух роликах левая колонка показывает игру, затем идут версия до текущей правки, новая сборка и конь отдельно. С 18-й секунды увеличена голова.</p></section>"""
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
<p>У каждого коня своя текстура, общая для всех ракурсов и фаз. В интерактивном просмотре можно остановиться на любом кадре, отключить кузов или человека, сопоставить форму и окраску с игрой.</p>
<nav><a class="focus" href="{rows[0]['page']}">Конь лучника · 32 ракурса</a><a href="{link(rider/'models.mp4')}">Перенос с коня всадника · MP4</a>
<a href="{link(output_folder('teams_v1321','review')/'index.html')}">Предыдущая версия и парная упряжка</a></nav>
</header>
{feature}
{''.join(description(row) for row in rows)}
<footer><p>Для замеров использованы те же 32 ракурса и 45 фаз, по которым подгоняли модель. Силуэт измерен как площадь пересечения масок, делённая на площадь их объединения. Ошибка RGB считается по общим пикселям без внешнего света, по шкале от 0 до 255. Эти оценки не проверяют скрытые поверхности и анатомию.</p></footer></body></html>"""
    (root/"index.html").write_text(page,encoding="utf-8")
    save(root/"index.json",dict(rider=sha(rider/"video.json"),units=rows,files={f.name:sha(f) for f in root.iterdir()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dest")
    args=parser.parse_args()
    throttle(2)
    release(output_folder(args.dest,"review"))