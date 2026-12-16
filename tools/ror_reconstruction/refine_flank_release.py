"""Validate and pack the separate horses and the shaded assemblies with measurements."""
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
from refine_silhouette_publish import evaluate
from refine_source import output_folder,discover,ASSETS
from refine_steed_release import topology,sequence
from refine_wood_delivery import TEAMS,proof


def compare(prior,latest,values):
    # The latest two steps did not change camera, source, pose count or crop.
    history,_=sequence(prior,latest)
    sequence(latest,values)
    if not np.array_equal(values[:,:,0,:2],values[:,:,1,:2]):
        raise ValueError("Check outline preservation")
    step=evaluate(values)
    total=evaluate(np.concatenate((history[:,:,:1],values[:,:,1:]),2))
    if step["after"]["mae"]>=step["before"]["mae"]:raise ValueError("Check RGB")
    return step,total


def check_flanks(info,side,asset):
    if (side["donor"]!=asset or side["frames"]!=450 or
            len(set(side["angles"]))!=10 or set(side["angles"])&{0,2,14,16,20,28}):
        raise ValueError("Check comparison views")
    for group in ("cloth","coat","weighted"):
        a,b=side[group]
        if not (0.<b<a):raise ValueError("Check "+group)
    for group in ("sharp","angle","energy"):
        if info["after"][group]>=info["before"][group]:raise ValueError("Check flank curvature")
    return {k:side[k] for k in ("cloth","coat","weighted","frames","pixels","angles","better")}


def package(out,name):
    def folder(k):return output_folder(k,name)
    model,report,film,body,viewer,tracks,regions=map(folder,(
        "saddle_v1356","rider_v1357","velvet_v1358","sweep_v1357","review_v1359","logs_v1357","faults_v1358"))
    original,earlier=map(folder,("roan_v1337","trot_v1338"))
    standard,first=map(folder,TEAMS[name][:2])
    flank=folder("panels_v1357")
    side=checked(flank,"flank.json")
    baseline=checked(first,"audit.json")
    old=checked(earlier,"audit.json")
    old_model=checked(original,"actors.json")
    prior=folder(old_model["rig"])
    feather=checked(prior,"result.json")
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
                                   track["source"],side["source"],zones["source"]))
            or any(t!=ref for t in (movie["reference"],old["source"],rec["original"]))):
        raise ValueError("Source mismatch")
    if (len(movie["chapters"])!=13 or len(movie["decoded"])!=13 or max(movie["decoded"])>4.
            or rec["protected"]!=0. or zones["phase"]!=summary["summary"]["after"]["phase"]
            or track["ground"]["Horse"]["support_shift"]!=0.):
        raise ValueError("Check playback, protection or regional reference")
    if name=="chariot_archer" and (track["fixed_rear"]!=8885 or not old_model["colour"]["fit"]["markings"]):
        raise ValueError("Check transferred rear and coat")
    files=[s+".glb" for s in (*actors(name),"assembly")]
    for item in files:
        status=read(model/(item[:-4]+".validation.json"))["issues"]
        if status["numErrors"] or status["numWarnings"]:raise ValueError("Check "+item)
    for item in files[1:3]:
        if sha(original/item)!=sha(model/item):raise ValueError("Changed "+item)
    if (not rec.get("flank") or rig["source"]!=old_model["source"] or
            baseline["source"]!=sha(standard/"actors.json") or old_model["original"]!=baseline["source"]
            or movie["donor"]!=side["donor"] or old_model["source"]!=sha(prior/"result.json")):
        raise ValueError("Check model lineage")
    for f in ("surface.npz","skin.npz","standing.npz"):
        if sha(root/f)!=sha(prior/f):raise ValueError("Changed "+f)
    asset=sha(discover(ASSETS)["scythed_chariot"].sheet)
    sides=check_flanks(rig,side,asset)
    prev=np.load(earlier/"scores.npz")["values"]
    values=np.load(report/"scores.npz")["values"]
    step,total=compare(np.load(first/"scores.npz")["values"],prev,values)
    proof(dict(summary=total,rear=summary["rear"]),dense,rec,rig)
    if (step!=summary["summary"] or summary["horse"][1]!=summary["horse"][0]):
        raise ValueError("Check outline measurements")
    mesh=topology(root,model,feather)
    delta=values[:,:,1,2]-values[:,:,0,2]
    cases=np.argwhere(delta>0.)
    losses=[dict(view=int(d),phase=int(t)+1,rgb=float(delta[d,t])) for d,t in cases]
    stats=out/(name+".json")
    save(stats,dict(model=key,previous=ref,mesh=mesh,step=step,complete=total,regressions=losses,
                    flanks=sides,geometry=[rig["before"],rig["after"]]))
    paths={item:model/item for item in files}
    paths.update({"audit.json":report/"audit.json","scores.npz":report/"scores.npz",
                  "previous.npz":earlier/"scores.npz","contacts.json":root/"result.json",
                  "blender.json":body/"dense.json","actors.json":model/"actors.json","regions.png":regions/"regions.png",
                  "regions.json":regions/"regions.json","tracks.json":tracks/"proof.json","comparison.json":stats,
                  "flank.json":flank/"flank.json","sides.npy":flank/"sides.npy","start.npz":first/"scores.npz"})
    note=(TITLES[name]+"\n\nФайл assembly.glb содержит три отдельных скелета и общую анимацию. "
          "При разборе используйте "+", ".join(files[:3])+". В сборке на коне есть тень от оглоблей, "
          "на полу есть тень от ног человека. В отдельных файлах эти тени сняты.\n"
          "Сравнение с игровыми кадрами выполнено по базовому цвету без дополнительного света. "
          "IoU относится к видимому контуру всей сборки.\n"
          "В start.npz, previous.npz и scores.npz у values оси идут в порядке ракурс, фаза, версия до или после, "
          "затем три метрики — IoU, IoU нижней трети, средняя абсолютная ошибка RGB. В comparison.json указаны "
          "сводки по сборке и все ухудшения RGB текущей версии. Фазы пронумерованы с единицы.\n"
          "В sides.npy оси идут в порядке ракурс из flank.json, фаза, материал (ткань или прочее), "
          "число пикселей и суммы абсолютных ошибок до и после. Сопоставление с парной упряжкой приближённое.\n")
    archive=out/(name+".zip")
    with ZipFile(archive,"x",compression=ZIP_DEFLATED,compresslevel=2) as z:
        for entry,path in paths.items():z.write(path,entry)
        z.writestr("README.txt",note.encode("utf-8-sig"))
    with ZipFile(archive) as z:
        for entry,path in paths.items():
            if sha256(z.read(entry)).hexdigest()!=sha(path):raise ValueError("Corrupt "+entry)
    print(name,step,total["worse"],mesh,flush=True)
    return dict(name=name,title=TITLES[name],page=link(viewer/"index.html"),regions=link(regions/"regions.png"),
                video=link(film/"models.mp4"),poster=link(film/movie["chapters"][0]["poster"]),zip=archive.name,
                scene=link(model/"assembly.glb"),horse=link(model/"horse.glb"),summary=step,complete=total,
                flanks=sides,losses=len(losses),report=stats.name,sha256=sha(archive),model=key)


def description(row):
    summary=row["summary"]
    a,b=summary["before"],summary["after"]
    colours=f"{a['mae']:.2f} → {b['mae']:.2f}".replace(".",",")
    side=row["flanks"]
    x,y=side["weighted"]
    proxy=f"{x:.2f} → {y:.2f}".replace(".",",")
    detail=("У лучника тёмная полоса пересекала синюю попону. Посмотрите на левый бок и на переход ткани к крупу."
            if row["name"]=="chariot_archer" else
            "У обычной колесницы на боку коня оставалась золотистая дуга. Сравните «До» и «После» на D16 и D00.")
    return f"""<section>
<h2>{row['title']}</h2>
<p>{detail}</p>
<nav><a class="focus" href="{row['page']}">Сравнить в 32 ракурсах</a>
<a href="{row['video']}">Открыть MP4</a><a href="{row['regions']}">Карта расхождений</a>
<a href="{row['horse']}" download>Конь GLB</a><a href="{row['scene']}" download>Сборка GLB</a>
<a href="{row['zip']}" download>Модели и проверки ZIP</a></nav>
<video controls playsinline preload="none" poster="{row['poster']}" src="{row['video']}"></video>
<p>Средний IoU силуэта &nbsp; <b>{percent(b['mean'])}</b>
 &nbsp; · &nbsp; Ошибка RGB сборки &nbsp; <b>{colours}</b>
 &nbsp; · &nbsp; Ошибка RGB под оглоблями по образцу &nbsp; <b>{proxy}</b></p>
<p>Цвет сборки стал ближе к игре в {summary['better_rgb']} из 1 440 кадров, дальше в {row['losses']}.
В сравнении с открытым боком коня из парной упряжки ошибка снизилась в {side['better']} из 450 кадров.
<a href="{row['report']}">Отчёт и перечень ухудшений</a></p>
</section>"""


def release(root):
    root.mkdir(exist_ok=False,parents=True)
    rows=[package(root,n) for n in ("chariot_archer","chariot")]
    title="Кони колесниц · Круп, ноги и попона"
    rider=output_folder("donor_v1360","chariot_archer")
    record=checked(rider,"video.json")
    if (len(record["decoded"])!=15 or record["model"]!=rows[0]["model"] or max(record["decoded"])>4. or
            record["reference"]!=sha(output_folder("actors_v1191","chariot_archer")/"actors.json")):
        raise ValueError("Check the registered cavalry comparison")
    feature=f"""<section><h2>Круп и задние ноги коня лучника</h2>
<p>В первые 21 секунду сравните коня тяжёлого всадника в игре, модель до переноса, нового коня и готовую сборку.
Затем слева появится исходная колесница из игры. У всадника 30 фаз за цикл, у колесницы 45.</p>
<video controls playsinline preload="none" poster="{link(rider/'donor_20.png')}" src="{link(rider/'models.mp4')}"></video>
<p>Хвост местами перекрывает заднюю ногу. В двух роликах ниже в первые 12 секунд слева видна парная упряжка из игры.
Дальше слева идёт оригинал нужной колесницы, рядом конь до и после правки, справа сборка. С 24-й секунды сравниваются обе сборки и отдельно показан конь.</p></section>"""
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
<p>Уберите колесницу в просмотрщике и сравните коня до и после правки. В отдельной модели с бока сняты следы оглоблей. В сборке их тень сохранена. Текстуру скрытых участков восстановили по бокам коней из парной упряжки.</p>
<nav><a class="focus" href="{rows[0]['page']}">Конь лучника · 32 ракурса</a><a href="{link(rider/'models.mp4')}">Перенос с коня всадника · MP4</a>
<a href="{link(output_folder('tack_v1342','review')/'index.html')}">Предыдущая версия</a></nav>
</header>
{feature}
{''.join(description(row) for row in rows)}
<footer><p>Для замеров использованы те же 32 ракурса и 45 фаз, по которым подгоняли модель. Силуэт измерен как площадь пересечения масок, делённая на площадь их объединения. Ошибка RGB считается по общим пикселям без внешнего света, по шкале от 0 до 255. Для скрытых участков взяты 10 других ракурсов парной упряжки, которые не использовались для переноса цвета. Это ориентир. У исходной колесницы часть шерсти и ткани закрыта на спрайтах.</p></footer></body></html>"""
    (root/"index.html").write_text(page,encoding="utf-8")
    save(root/"index.json",dict(rider=sha(rider/"video.json"),units=rows,files={f.name:sha(f) for f in root.iterdir()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dest")
    args=parser.parse_args()
    throttle(2)
    release(output_folder(args.dest,"review"))