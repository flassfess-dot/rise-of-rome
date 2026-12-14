"""Static, offline review page. A refresh never interrupts an open movie."""
from html import escape as h
import json

from night_source import FAMILIES

HEAD = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RoR · Проверка движения</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:32px 22px 80px;max-width:1220px;
background:#111921;color:#e8eef4;font:16px/1.5 Segoe UI,Arial,sans-serif}
h1,h2,p{margin:0 0 12px}h1{font-size:clamp(28px,4vw,48px);letter-spacing:-.03em}
h2{font-size:23px;overflow-wrap:anywhere}a{color:#77e4c4;text-underline-offset:4px}
small,.sub{color:#abbfce}small{font-size:14px}header{margin-bottom:28px}
progress{width:100%;height:8px;accent-color:#77e4c4}section{display:grid;gap:22px}
article{background:#1b2835;border-radius:14px;padding:20px;display:grid;gap:24px;
grid-template-columns:1.35fr 1fr;align-items:center}video{display:block;width:100%;
background:#101820;border-radius:7px;aspect-ratio:16/9}nav{display:flex;flex-wrap:wrap;gap:8px 18px}
.warn{color:#ffc480}.danger{color:#ff9076}b{color:#99f2d5}
button,select{background:#233648;color:#d9e8f4;border:1px solid #3b5263;border-radius:6px;
padding:8px 12px;font:inherit;cursor:pointer}form{display:flex;flex-wrap:wrap;gap:14px;margin:16px 0}
[hidden]{display:none}@media(max-width:800px){article{grid-template-columns:1fr;padding:12px}}
</style><body><header><small>RISE OF ROME &nbsp; / &nbsp; 3D &nbsp; / &nbsp; CPU</small>
<h1>Проверка движения</h1>"""

FOOT = """</section><script>
function jump(btn, frame, play) {
  const film=btn.closest('article').querySelector('video');
  function position(){
    film.pause();
    film.currentTime=(frame+0.25)/30;
    if(play) film.play();
  }
  if(film.readyState) position();
  else {
    film.addEventListener('loadedmetadata',position,{once:true});
    film.load();
  }
}
function filter(){
const f=document.querySelector('#family').value, q=document.querySelector('#kind').value;
document.querySelectorAll('article').forEach(el=>{
el.hidden=!!((f && el.dataset.family!==f)||(q && el.dataset.kind!==q))
})
}
</script></body></html>"""


def card(root, pointer, current):
    item = json.loads(pointer.read_bytes())
    folder = pointer.parent/item["run"]
    link = folder.relative_to(root).as_posix()
    task = json.loads((folder/"task.json").read_bytes())
    group, name = task["group"], task["name"]
    title = f'<small>{FAMILIES[group]} &nbsp; / &nbsp; {item["run"][:8]}</small><h2>{h(name)}</h2>'
    if item["state"] != "ready":
        state = {"running": "Обрабатывается" if current else "Прервано", "stopped": "Остановлено",
                 "failed": "Ошибка"}[item["state"]]
        text = f'<div>{title}</div><div class="danger">{state} · <a href="{link}/run.log">Журнал</a></div>'
        rank, kind = -1, "pending"
    else:
        s = json.loads((folder/"report.json").read_bytes())["stats"]
        rank = s["worst"]
        flags = " · ".join(s["flags"])
        kind = "review" if flags else "ok"
        if kind == "ok":
            rank += 2
        block = s["video_frames"] - (8-s["view"]//4)*s["period"]
        text = f"""
        <div><video controls preload="none" poster="{link}/worst.png" src="{link}/comparison.mp4"></video>
        <nav style="margin-top:10px">
        <button onclick="jump(this,0,true)">С начала</button>
        <button onclick="jump(this,{block},true)">Группа D{s['view']//4*4:02}–D{s['view']//4*4+3:02}</button>
        <button onclick="jump(this,{block+s['phase']},false)">Худшая фаза</button></nav></div>
        <div>{title}
        <p><b>{s['mean']:.1%}</b> в среднем по силуэту · минимум <b>{s['worst']:.1%}</b>
        <br>Худший кадр &nbsp; D{s['view']:02} &nbsp; / &nbsp; фаза {s['phase']+1} из {s['period']}</p>
        <p class="warn">{h(flags) if flags else 'Без автоматических замечаний'}</p>
        <p class="sub">32 ракурса · {s['period']} фаз из {task['frames']} · {s['seconds']:.0f} c
        <br>Растяжение P99 ×{s['stretch_p99']:.2f} · пик контактов на фазе {s['peak']+1:g}</p>
        <nav><a href="{link}/issues.png">Разница контуров</a><a href="{link}/comparison.mp4">MP4</a>
        <a href="{link}/walk.glb">GLB</a><a href="{link}/report.json">Отчёт</a>
        <a href="{link}/geometry.json">Сетка</a><a href="{link}/measurements.json">Все фазы</a>
        <a href="{link}/run.log">Журнал</a></nav></div>"""
    return rank, f'<article data-family="{group}" data-kind="{kind}">{text}</article>'


def publish(root, job):
    count = job["done"]+job["skipped"]+job["errors"]
    cards = []
    for pointer in sorted((root/"runs").glob("*/latest.json")):
        try:
            cards.append(card(root, pointer, pointer.parent.name == job["current"]))
        except (ValueError, KeyError, OSError):
            cards.append((-2, f'<article class="danger">Повреждён отчёт · {h(pointer.parent.name)}</article>'))
    options = "".join(f'<option value="{key}">{label}</option>' for key, label in FAMILIES.items())
    header = f"""<p><b>{h(job["status"])}</b> &nbsp; {h(job["current"])} &nbsp; · &nbsp; {count} / {job['total']}</p>
    <progress max="{job['total']}" value="{count}"></progress>
    <p class="sub">В этой очереди готово {job['done']} · уже собрано {job['skipped']} · ошибок {job['errors']}
    &nbsp; / &nbsp; {job['threads']} пот. CPU &nbsp; / &nbsp; {job["time"].replace("T", " ")}</p>
    <p>Показаны последние попытки всех запусков. Сначала ошибки и модели с наибольшим расхождением.
    Слева в видео оригинал, справа автоматическая реконструкция. Обложка показывает худшую фазу.</p>
    <form><select id="family" aria-label="Семейство" onchange="filter()">
    <option value="">Все семейства</option>{options}</select>
    <select id="kind" aria-label="Статус" onchange="filter()"><option value="">Все результаты</option>
    <option value="review">Проверить</option><option value="ok">Без замечаний</option>
    <option value="pending">Незавершённые</option></select>
    <button type="button" onclick="location.reload()">Обновить</button></form>
    <small>Процент показывает пересечение силуэтов, делённое на их объединение. Он не оценивает анатомию.
    D00–D31 — ракурсы игры. Нумерация фаз начинается с 1.</small></header><section>"""
    swap = root/"index.tmp"
    swap.write_text(HEAD+header+"".join(text for _, text in sorted(cards))+FOOT, encoding="utf-8")
    swap.replace(root/"index.html")