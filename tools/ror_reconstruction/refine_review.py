"""Make one local review page for several immutable experiment folders."""
import argparse
from datetime import datetime
import html
import hashlib
import json
import re
from collections import defaultdict

from refine_source import ROOT, ASSETS, discover
from refine_suite import verified
from night_worker import save,sha
from night_batch import select


def regressions(accepted,candidate):
    """Compare measured results only when the reference and the checks coincide."""
    if accepted["reference"]!=candidate["reference"] or accepted["samples"]!=candidate["samples"]:
        return ["разные исходные данные"]
    a,b=accepted["after"],candidate["after"]
    flags=[label for k,label in [("mean","среднее"),("worst","минимум"),("bottom","низ")]
           if b[k]<a[k]]
    if b["rgb_mae"]>a["rgb_mae"]:flags.append("цвет")
    if any(candidate[k]>accepted[k] for k in ["peak_pairs","hits","total_pairs"]):
        flags.append("пересечения")
    if accepted.get("detail"):
        prior=accepted["detail"]
        item=candidate.get("detail")
        if (not item or item["before"]!=prior["before"] or
            any(item["after"][k]<prior["after"][k] for k in ("recall","iou"))):
            flags.append("тонкая деталь")
        check=candidate.get("feature")
        if not check or check["max_pairs"][2] or check["rigid_error_px"]>.001:
            flags.append("жёсткость линии")
    if accepted.get("carried"):
        prior=accepted["carried"]
        item=candidate.get("carried")
        if (not item or item["max_pairs"][1]>prior["max_pairs"][1] or
            item["max_pairs"][2]>prior["max_pairs"][2] or item["rigid_error_px"]>.001 or
            item["grip_worst_px"] is None or item["grip_worst_px"]>1.0):
            flags.append("корзина")
    if candidate["loop"]>1.e-5:flags.append("стык цикла")
    topo=candidate["topology"]
    if any(topo.get(k,1) for k in ("boundary_edges","edges_over_two_faces","rest_area_under_1e-12_m2")):
        flags.append("топология")
    return flags


def build(versions,candidates=(),batch=None):
    root=ROOT/"experiments"
    units=select(discover(ASSETS),None,None,None)
    wanted={x.name for x in units}
    models=defaultdict(list)
    if len(set(versions)|set(candidates))!=len(versions)+len(candidates):raise ValueError('Specify each version only once')
    for version in [*versions,*candidates]:
        if not re.fullmatch(r"[a-z0-9_]+",version):
            raise ValueError(version)
        for file in sorted((root/version).glob("*/report.json")):
            folder=file.parent
            if not verified(folder):
                print("Skipping incomplete folder",folder,flush=True)
                continue
            r=json.loads(file.read_bytes())
            key=r["name"]
            if key not in wanted or folder.name!=key:
                continue
            def load(path):
                return json.loads((folder/path).read_bytes()) if (folder/path).is_file() else None
            data=dict(name=key,version=version,before=r["before"],after=r["after"],
                      samples=r["samples"],peak_pairs=r["max_pairs"],phase=r["peak"],
                      hits=r["hit_samples"],loop=r["loop_error"],topology=r["topology"],
                      keys=r["registration"]["period"]*32,checks=r["checks"],
                      wheels=load("wheels.json"),detail=load("detail.json"),narrow=load("thin-region.json"),
                      separation=load("separation.json"),contacts=load("contacts.json"),islands=load("islands.json"))
            audit=ROOT/"consistency"/(key+".json")
            data["conflict"]=None
            if audit.is_file():
                report=json.loads(audit.read_bytes())
                if report["registration"]==r["registration"]:
                    data["conflict"]=report["worst"]
            geometry=load("geometry.json")
            data.update(reference=hashlib.sha256(json.dumps([r["registration"],r["angle"],r["previous_hash"]],
                                    sort_keys=True).encode()).hexdigest(),
                        total_pairs=sum(geometry["crossing_pairs"]),carried=geometry.get("carried"),feature=geometry.get("feature"),regressions=[])
            if version in candidates and models[key]:
                data["regressions"]=regressions(models[key][-1],data)
                if data["regressions"]:
                    models[key].insert(len(models[key])-1,data)
                    continue
            models[key].append(data)

    def issue_score(x):
        return x["after"]["worst"]

    # Version order is explicit so a new experiment cannot silently replace a
    # comparison just because it scored higher on one of the metrics.
    order=sorted(models,key=lambda k:issue_score(models[k][-1]))
    rows=[]
    def row(x,alternate=False):
        a,b=x["before"],x["after"]
        name=x["name"]
        base=x["version"]+"/"+name+"/"
        tag=x["version"]
        links=" ".join(f'<a href="{base}{file}">{text}</a>' for file,text in [
            ("compare.mp4","Видео"),("old-worst.png","До"),("worst.png","После"),("peak-nearest.png","Контакт"),
            ("walk.glb","GLB"),("report.json","JSON")] if (root/base/file).is_file() and (file!="peak-nearest.png" or x["peak_pairs"]))
        note=""
        if x["narrow"] and x["narrow"]["summary"]["pixels"]:
            z=x["narrow"]["summary"]
            note=f'Тонкие области · полнота {z["before"]:.1%} → {z["after"]:.1%}'
        if x["detail"]:
            z=x["detail"]
            note=f'Тонкая линия · доля восстановленных пикселей {z["before"]["recall"]:.1%} → {z["after"]["recall"]:.1%}, IoU {z["after"]["iou"]:.1%}'
        if x["feature"]:
            z=x["feature"]
            note+=f' · макс. пар на теле {z["max_pairs"][0]}, с линией {z["max_pairs"][1]}, внутри линии {z["max_pairs"][2]}'
        if x["wheels"]:
            z=x["wheels"]
            note=f'Спиц {z["source"]["spokes"]} · оборотов {z["refined"]["turns"]:.3f} · ошибка профиля {z["profile_mae_before"]:.1%} → {z["profile_mae_after"]:.1%}'
        if x["separation"]:
            note+=f' · мин. зазор между лошадьми {x["separation"]["min_gap_px"]:.2f} пикс.'
        if x["contacts"]:
            note+=f' Замер до правки сетки · максимум {x["contacts"][0][1]} пар на GPU'
        if x["conflict"] and x["conflict"]["conflict_3"]:
            z=x["conflict"]
            note+=f' <a href="../consistency/{name}.json">Исходник D{z["direction"]:02} · фаза {1+z["phase"]} · расхождение {z["conflict_3"]} / {z["pixels"]} пикс.</a>'
        if x["islands"]:
            n=sum(bool(part["removed"]) for part in x["islands"])
            note+=f' <a href="{base}islands.json">Убрано фрагментов · {n} из {len(x["islands"])}</a>'
        if x["carried"]:
            z=x["carried"]
            note+=f' Корзина · пик пересечений с телом {z["max_pairs"][1]} · внутри {z["max_pairs"][2]}'
            if z["grip_worst_px"] is not None:
                note+=f' · макс. зазор у ладони {z["grip_worst_px"]:.2f} пикс.'
        if x["regressions"]:
            note+="<br>Оставлена предыдущая версия. Причина — "+", ".join(x["regressions"])
        if note:note=f'<div class="note">{note}</div>'
        flag="risk" if x["peak_pairs"] else "pass"
        return f'''<tr class="{"alt" if alternate else "main"}"><td>{name}<small>{tag}</small></td>
        <td>{a["mean"]:.2%}</td><td><strong>{b["mean"]:.2%}</strong></td>
        <td>{b["worst"]:.2%}<small>D{b["view"]:02} · фаза {1+b["phase"]}</small></td>
        <td>{b["bottom"]:.2%}</td><td>{b["rgb_mae"]:.2f}</td>
        <td class="{flag}">{x["peak_pairs"]}<small>{x["hits"]} / {x["samples"]}</small></td>
        <td>{b["keys_99"]} / {x["keys"]}</td><td>{links}{note}</td></tr>'''
    for name in order:
        records=models[name]
        rows.append(row(records[-1]))
        rows.extend(row(z,True) for z in reversed(records[:-1]))
    current=[models[k][-1] for k in order]
    count=len(current)
    mean=sum(z["after"]["mean"] for z in current)/max(1,count)
    passing=sum(z["after"]["mean"]>=.99 for z in current)
    clear=sum(z["peak_pairs"]==0 for z in current)
    pending=sorted(wanted-set(order))
    stamp=datetime.now().isoformat(" ",timespec="minutes")
    save(root/"review.json",dict(time=stamp,versions=versions,candidates=candidates,mean=mean,over99=passing,clear=clear,
                                pending=pending,variants=dict(models)))
    highlight=""
    if (root/"highlights.mp4").is_file() and (root/"highlights.json").is_file():
        reel=json.loads((root/"highlights.json").read_bytes())
        if sha(root/"highlights.mp4")==reel["sha256"]:
            highlight=f'<p><a href="highlights.mp4">Общий ролик · {reel["frames"]/reel["fps"]:.1f} с</a></p>'
    if (root/"issues.mp4").is_file() and (root/"issues.json").is_file():
        reel=json.loads((root/"issues.json").read_bytes())
        if sha(root/"issues.mp4")==reel["sha256"]:
            markers=[]
            for item in reel["chapters"]:
                n=item.get("worst_frame")
                if n is None:continue
                second=n/reel["fps"]
                key=item["case"]
                when=int(second)
                markers.append(f'<a href="issues.mp4#t={max(0.,second-.5):.2f}">'
                               f'{when//60}:{when%60:02} · {html.escape(key)} · D{item["view"]:02}</a>')
            highlight+=f'<details><summary>Проблемные места · {len(markers)} моделей</summary>'
            highlight+=f'<p><a href="issues.mp4">Весь ролик · {reel["frames"]/reel["fps"]:.1f} с</a></p>'
            highlight+='<p>Худший ракурс и два соседних. Ссылки открывают видео за полсекунды до худшей позы. '
            highlight+='Метки указывают время этой позы в конкретном варианте модели.</p>'+"<br>".join(markers)+"</details>"
    queue='<a href="pixels_v3/index.html">Ход фоновой очереди</a>' if (root/"pixels_v3/index.html").is_file() else ""
    if batch is not None:
        if not re.fullmatch(r"[a-z0-9_]+",batch):raise ValueError(batch)
        if (root/batch/"index.html").is_file():queue=f'<a href="{batch}/index.html">Дополнительная обработка</a>'
    doc=f"""<!doctype html><html lang="ru"><meta charset="utf-8"><title>Контроль ходьбы</title>
    <style>body{{margin:3vw;background:#101722;color:#f3f6f7;font:15px/1.5 Segoe UI,sans-serif}}
    h1{{font-size:30px;margin:6px 0}}strong,.pass{{color:#81e7c4}}.risk{{color:#ffb786}}
    section{{display:flex;flex-wrap:wrap;gap:40px;margin:20px 0}}section strong{{display:block;font-size:26px}}
    p{{max-width:1070px}}a{{color:#aedaff;margin-right:8px}}small,.note{{display:block;color:#a6bbc9;font-size:13px}}
    table{{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%}}
    th,td{{border-bottom:1px solid #293849;white-space:nowrap;text-align:right;padding:10px 8px}}
    th{{background:#213145;position:sticky;top:0}}td:first-child,td:last-child{{text-align:left}}
    .alt{{display:none;background:#172334}}#show:checked~table .alt{{display:table-row}}
    details{{margin:16px 0;max-width:1120px}}summary,label{{cursor:pointer}}</style>
    <body><small>Срез на {stamp} · {queue}</small>
    <h1>Проверка моделей в движении</h1>{highlight}
    <section><div>Собрано<strong>{count} / {len(wanted)}</strong></div>
    <div>Среднее по готовым<strong>{mean:.2%}</strong></div>
    <div>Силуэт от 99% в среднем<strong>{passing} / {count}</strong></div>
    <div>Без пересечений в проверке<strong>{clear} / {count}</strong></div></section>
    <p>Видео показывает оригинал, ночную сборку и текущий вариант. Сначала идут модели с самыми низкими
    оценками отдельного кадра. Для каждой взят последний проверенный вариант в указанном списке версий.
    Результаты экспериментов могут уступать предыдущим по отдельным показателям.
    Дополнительный проход заменяет основную строку только после сопоставления силуэта, цвета,
    пересечений и геометрии. Причины отклонения видны в раскрытых строках.</p>
    <details><summary>Как читать таблицу</summary><p>Среднее и минимум IoU рассчитаны по всем фазам с 32 направлений.
    «Низ» показывает нижнюю треть в двух профилях. RGB показывает среднюю ошибку цвета от 0 до 255
    на общих пикселях. В столбце «Пары» указаны пиковое число пересекающихся пар треугольников и
    доля отсчётов с пересечениями в Blender. На фазу приходится четыре отсчёта.
    Для части носильщиков отдельно проверены исходники D00, D01, D16 и D31. Подпись «Исходник»
    указывает на кадр с наибольшей долей пикселей, для которых на любой проверенной глубине
    расходятся минимум три другие исходные маски при допуске в пиксель. Эти пиксели входят в IoU.
    Кнопки «До» и «После» открывают худший кадр соответствующей версии, «Контакт» показывает ближайшую
    целую фазу к пику пересечений. Подробные данные доступны в <a href="review.json">JSON</a>.</p></details>
    <details><summary>Без проверенной сборки · {len(pending)}</summary>{html.escape(', '.join(pending))}</details>
    <input id="show" type="checkbox"><label for="show"> Показать предыдущие эксперименты</label>
    <table><thead><tr><th>Модель</th><th>До</th><th>После</th><th>Мин.</th><th>Низ</th><th>RGB</th>
    <th>Пары</th><th>Кадры ≥99%</th><th>Материалы</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
    </body></html>"""
    tmp=root/"review.tmp"
    tmp.write_text(doc,encoding="utf-8")
    tmp.replace(root/"review.html")
    print(root/"review.html",count,mean,passing,clear,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("versions",nargs="+",help="Earlier versions first")
    parser.add_argument("--candidates",nargs="+",default=[])
    parser.add_argument("--batch")
    args=parser.parse_args()
    build(args.versions,args.candidates,args.batch)