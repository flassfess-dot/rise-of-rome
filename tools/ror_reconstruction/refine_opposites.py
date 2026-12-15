"""Audit horizontal support in opposite original views at the registered times."""
import argparse
import base64
import csv
import html
import io
import json
import re
import numpy as np

from night_worker import save,sha,throttle
from refine_source import ROOT,discover,ASSETS,PixelCentre


def support(sequence):
    size=sequence.orbit.canvas_size
    if sequence.orbit.anchor[0]*2!=size-1:
        raise ValueError("This audit expects a centred horizontal hotspot")
    active=np.empty((32,sequence.period,size),bool)
    for d in range(32):
        for p in range(sequence.period):
            active[d,p]=(np.asarray(sequence.frame(d,p).getchannel("A"))>127).any(axis=0)
    return active


def bounds(active):
    if (active.dtype!=np.bool_ or active.ndim!=3 or active.shape[0]!=32 or
            not active.any(2).all()):raise ValueError("Expected 32 non-empty binary view strips")
    first=active[:16]
    opposite=active[16:,:,::-1]
    result=[]
    for mask in [first,opposite]:
        result.append(np.stack([mask.argmax(2),mask.shape[2]-1-mask[:,:,::-1].argmax(2)],axis=2))
    return np.stack(result,axis=2)


def summarize(array):
    error=np.abs(array[:,:,0]-array[:,:,1])
    peaks=error.max(2)
    d,p,edge=np.unravel_index(error.argmax(),error.shape)
    return dict(pairs=peaks.size,over1=int((peaks>1).sum()),over3=int((peaks>3).sum()),
                mean=float(peaks.mean()),maximum=int(peaks.max()),view=int(d),phase=int(p),
                edge=int(edge),coords=array[d,p].tolist())


def embed(frame):
    buffer=io.BytesIO()
    frame.save(buffer,format="PNG")
    return "data:image/png;base64,"+base64.b64encode(buffer.getvalue()).decode("ascii")


def audit(key,source,save_to):
    units=discover(ASSETS)
    data=json.loads(source.read_bytes())
    all_rows=[]
    previews={}
    table=io.StringIO()
    writer=csv.writer(table,delimiter=";")
    writer.writerow(["Юнит","Ракурс","Ответный ракурс","Фаза от 1","Левая","Правая",
                    "Ответная левая после отражения","Ответная правая после отражения","Отклонение, пикс."])
    for name in sorted(data["variants"]):
        z=data["variants"][name][-1]
        folder=source.parent/z["version"]/name
        rec=json.loads((folder/"report.json").read_bytes())
        seq=PixelCentre(units[name])
        if json.loads(json.dumps(seq.manifest()))!=rec["registration"]:
            raise ValueError(f"Different source registration for {name}")
        values=bounds(support(seq))
        row=summarize(values)
        d,p=row["view"],row["phase"]
        err=np.abs(values[:,:,0]-values[:,:,1]).max(2)
        row.update(name=name,period=seq.period,source=rec["registration"]["sha256"],
                   version=z["version"],worst=z["after"]["worst"],
                   worst_error=int(err[z["after"]["view"]%16,z["after"]["phase"]]),
                   sizes=values.tolist())
        for j in range(16):
            for t in range(seq.period):
                writer.writerow([name,j,j+16,t+1,*values[j,t].ravel(),err[j,t]])
        all_rows.append(row)
        previews[name]=[embed(seq.frame(v,p)) for v in (d,d+16)]
        print(name,row["maximum"],row["over1"],d,p+1,flush=True)
        del seq
    if sum(z["pairs"]*2 for z in all_rows)!=data["keys"]:
        raise ValueError("Missing or repeated frames")
    info=dict(baseline=key,reference_sha256=sha(source),keys=data["keys"],units=all_rows,
              over1=sum(z["over1"] for z in all_rows),over3=sum(z["over3"] for z in all_rows))
    save(save_to.with_suffix(".json"),info)
    save_to.with_suffix(".csv").write_bytes(table.getvalue().encode("utf-8-sig"))
    make_page(save_to,info,previews)
    print("summary",len(all_rows),info["keys"],info["over1"],info["over3"],flush=True)


def make_page(prefix,info,previews):
    items=[]
    root=html.escape(prefix.name)
    n=info["keys"]//2
    for z in sorted(info["units"],key=lambda r:(-r["maximum"],-r["over1"],r["name"])):
        name=z["name"]
        label=html.escape(name)
        d,p=z["view"],z["phase"]
        pair=previews[name]
        bounds=np.array(z["sizes"])[d]
        series=np.abs(bounds[:,0]-bounds[:,1]).max(1)
        bars=[]
        for i,k in enumerate(series):
            height=max(2.,float(k)*60/max(4,z["maximum"]))
            shade="#ee956f" if k>1 else "#63d3c4"
            bars.append(f'<i title="Фаза {i+1} · {int(k)} пикс." style="background:{shade};height:{height:.1f}px"></i>')
        kind="class=warm" if z["maximum"]>1 else ""
        left,right="Левая","Правая"
        edge=[left,right][z["edge"]]
        a,b=[row[z["edge"]] for row in z["coords"]]
        preview=f'<div class=photos><figure><img alt="D{d:02}" src="{pair[0]}"><figcaption>D{d:02}</figcaption></figure>'
        preview+=f'<figure><img alt="D{d+16:02}" style="transform:scaleX(-1)" src="{pair[1]}"><figcaption>D{d+16:02} · отражён</figcaption></figure></div>'
        items.append(f"""<details><summary><strong>{label}</strong><b {kind}>{z["maximum"]} пикс.</b>
          <span>{z["over1"]} из {z["pairs"]}</span><span>D{d:02} ↔ D{d+16:02}</span><span>Фаза {p+1}</span></summary>
          <div class=detail>{preview}<div><h3>{edge} граница · {a} и {b}</h3>
          <p>Отклонение в паре на каждой фазе. Наведите мышь на столбик, чтобы увидеть число пикселей.</p>
          <div class=bars>{''.join(bars)}</div>
          <p>На худшем кадре модели IoU {z["worst"]:.2%}. Расхождение исходных границ на нём составляет {z["worst_error"]} пикс.</p>
          <a href="{html.escape(z["version"])}/{label}/worst.png">Худший кадр модели</a></div></div></details>""")
    page=f"""<!doctype html><html lang=ru><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
    <title>Согласованность исходных ракурсов</title>
    <style>body{{margin:44px auto;padding:0 20px;max-width:1120px;color:#e3edf3;background:#0e1923;font:16px/1.5 system-ui}}
    h1{{font-size:clamp(23px,3vw,34px);line-height:1.15}}p{{max-width:890px;color:#b9c9d4}}a,b{{color:#68daca}}.warm{{color:#ffac83}}
    .line,summary{{display:grid;grid-template-columns:2fr 1fr 1fr 1fr .8fr;gap:12px;padding:13px 10px;align-items:center}}
    summary{{cursor:pointer}}.line{{font-size:13px;color:#acbdc9;margin-top:24px}}details{{border-top:1px solid #264052}}
    details[open],summary:hover{{background:#162634}}.detail,.photos{{display:flex;align-items:center;gap:12px;padding:10px;flex-wrap:wrap}}
    figure{{margin:0;text-align:center}}img{{display:block;max-width:220px;width:100%;margin:auto;background:#0e1923}}
    .detail>div:last-child{{flex:1;min-width:240px}}.bars{{display:flex;align-items:end;gap:3px;height:68px}}.bars i{{flex:1}}
    @media(max-width:750px){{summary,.line{{grid-template-columns:1fr 1fr}}.line{{display:none}}strong{{grid-column:span 2}}figure{{width:46%}}.photos{{width:100%}}}}</style>
    <h1>Границы спрайтов в противоположных ракурсах</h1>
    <p>Проверено {n:,} пар исходных кадров. В {info["over1"]:,} парах разница больше одного пикселя, в {info["over3"]:,} больше трёх.</p>
    <p>При ортографической проекции одной позы горизонтальные границы должны совпадать после отражения.
    Измеряем крайние столбцы непрозрачных пикселей по обеим сторонам относительно исходной точки привязки.
    На тонких деталях влияет округление. Расхождение помогает найти сложные кадры, но само по себе не доказывает ошибку в игре.</p>
    <p>Раскройте строку для просмотра исходников. Показана пара с наибольшим расхождением.
    Этот отчёт не меняет ни порядок фаз, ни оценку совпадения с оригиналом.</p>
    <a href="{root}.csv">Все измерения CSV</a> · <a href="review_{html.escape(info['baseline'])}.html">Сравнение моделей</a>
    <div class=line><span>Юнит</span><span>Максимум</span><span>Пар свыше 1</span><span>Направления</span><span>Фаза</span></div>
    {''.join(items)}</html>"""
    prefix.with_suffix(".html").write_text(page.replace(f"{n:,}",f"{n:,}".replace(","," ")),encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--baseline",required=True)
    opt=parser.parse_args()
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,40}",opt.baseline):parser.error("Invalid reference name")
    throttle(2)
    home=ROOT/"experiments"
    prefix=home/("opposite_"+opt.baseline)
    audit(opt.baseline,home/("review_"+opt.baseline+".json"),prefix)