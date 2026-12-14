"""Resumable single-worker refinement with frozen source and side-by-side reviews."""
import argparse
from datetime import datetime
import html
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from night_source import discover,ASSETS
from night_worker import HERE,save,sha,throttle
from night_batch import lock,select,preflight
from refine_source import ROOT


def verified(folder):
    try:
        data=json.loads((folder/"report.json").read_bytes())
        return (all(sha(folder/f)==data["hashes"][f] for f in ("walk.glb","compare.mp4","scores.json","geometry.json"))
                and (folder/"worst.png").is_file() and (folder/"old-worst.png").is_file()
                and data["checks"][0]==0 and data["samples"]==4*data["registration"]["period"])
    except (OSError,ValueError,TypeError,KeyError):
        return False


def page(folder,status):
    rows=[]
    for p in folder.glob("*/report.json"):
        rec=json.loads(p.read_bytes())
        name=rec["name"]
        a,b=rec["before"],rec["after"]
        links=" ".join(f'<a href="{name}/{file}">{text}</a>' for file,text in [
            ("compare.mp4","Видео"),("old-worst.png","Проблемная поза до"),("worst.png","Худшая после"),
            ("walk.glb","GLB"),("report.json","Отчёт")])
        rows.append((b["mean"], f'''<tr><td>{name}</td><td>{a["mean"]:.2%}</td><td>{b["mean"]:.2%}</td>
        <td>{b["worst"]:.2%}</td><td>{b["bottom"]:.2%}</td><td>{b["rgb_mae"]:.1f}</td>
        <td>{rec["max_pairs"]}</td><td>{b["stretch"]:.2f}×</td><td>{links}</td></tr>'''))
    total=len(rows)
    mean=sum(row[0] for row in rows)/max(1,total)
    errors=' '.join(f'<a href="{x}/run.log">{x}</a>' for x in status["failed"])
    doc=f"""<!doctype html><html lang="ru"><meta charset="utf-8"><title>Контроль реконструкции</title>
    <style>body{{font:16px/1.6 Segoe UI,sans-serif;background:#111b26;color:#f1f5fa;margin:3vw}}
    table{{border-collapse:collapse;font-variant-numeric:tabular-nums}}td,th{{text-align:right;padding:8px;
    border-bottom:1px solid #354450;white-space:nowrap}}th{{background:#172534;position:sticky;top:0}}
    td:first-child,td:last-child{{text-align:left}}td:nth-child(3),b{{color:#82efd2;font-weight:600}}
    a{{color:#99ceed;margin-right:8px}}p{{max-width:1070px;color:#cad3dd}}</style>
    <body><h1>Проверка реконструкции · {folder.name}</h1>
    <p>{status['time']} &nbsp; / &nbsp; {html.escape(status['status'])} &nbsp; / &nbsp; {status['current']}</p>
    <p>Собрано <b>{total} из {len(status['queue'])}</b> · Среднее по готовым моделям <b>{mean:.2%}</b>
    · Цель 99% · Ошибок сборки {len(status['failed'])} {errors}</p>
    <p>В каждой строке новая и предыдущая версии проверены на тех же спрайтах с одной камерой.
    Процент показывает IoU силуэтов во всех фазах с 32 направлений. Указаны минимум, совпадение нижней
    трети в профиль, средняя ошибка цвета RGB из 255 на общей области, максимум пересекающихся
    пар треугольников и 99-й перцентиль растяжения. Готовность файла не означает приёмку модели.</p>
    <p>Видео идёт по фазам. Слева оригинал, в центре старая версия, справа новая. Обновите страницу для проверки статуса.</p>
    <table><thead><tr><th>Модель</th><th>До</th><th>После</th><th>Мин.</th><th>Низ</th><th>RGB</th><th>Пары</th><th>P99</th>
    <th>Материалы</th></tr></thead><tbody>{''.join(row for _,row in sorted(rows))}</tbody></table></body></html>"""
    tmp=folder/"index.tmp"
    tmp.write_text(doc,encoding="utf-8")
    tmp.replace(folder/"index.html")


def freeze(folder):
    src=folder/"source"
    manifest=folder/"source.json"
    if not manifest.exists():
        src.mkdir(exist_ok=True)
        for pattern in ("*.py","*.cpp","*.cu"):
            for p in HERE.glob(pattern):
                shutil.copy2(p,src/p.name)
        save(manifest,{f.name:sha(f) for f in sorted(src.iterdir()) if f.is_file()})
    for name,value in json.loads(manifest.read_bytes()).items():
        if sha(src/name)!=value:
            raise RuntimeError(f"Source changed {name}")
    return src


def worker_command(src,version,name,steps):
    base=[sys.executable,"-B"]
    args=[name,"--version",version,"--steps",str(steps)]
    if name in {"chariot","chariot_archer","scythed_chariot"}:
        flags=["--horse"]
        if name=="scythed_chariot":flags.append("--separate")
        return base+[str(src/"refine_wheels.py")]+args+flags
    if name in {"bowman","composite_bowman","improved_bowman"}:
        return base+[str(src/"refine_thin.py")]+args
    flags=["--centred","--export"]
    if name=="cavalry":flags.append("--horse")
    return base+[str(src/"refine_tune.py")]+args+flags


def run(folder,units,src,steps):
    status=dict(pid=os.getpid(),queue=units,done=[],failed=[],current="",version=folder.name,steps=steps)
    def update(msg):
        status.update(status=msg,time=datetime.now().isoformat(timespec="seconds"))
        save(folder/"status.json",status)
        try:
            page(folder,status)
        except (PermissionError,ValueError,KeyError) as exc:
            print("Review page busy or incomplete",exc,flush=True)
        print(status["time"],msg,status["current"],flush=True)
    update("Проверка")
    for name in units:
        if (folder/"stop").exists():
            break
        preflight(folder)
        dest=folder/name
        status["current"]=name
        if verified(dest):
            status["done"].append(name)
            update("Контрольные суммы совпали")
            continue
        if (dest/"report.json").exists():
            status["failed"].append(name)
            update("Неполный комплект, исходные файлы оставлены на месте")
            continue
        dest.mkdir(exist_ok=True,parents=True)
        update("В работе")
        argv=worker_command(src,folder.name,name,steps)
        with (dest/"run.log").open("ab") as log:
            result=subprocess.run(argv,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                  creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        if result.returncode or not verified(dest):
            status["failed"].append(name)
            update("Ошибка сборки")
        else:
            status["done"].append(name)
            update("Проверено")
    status["current"]=""
    update("Остановлено" if (folder/"stop").exists() else
           "Завершено с ошибками" if status["failed"] else "Завершено")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("start","run","stop"))
    parser.add_argument("--version",required=True)
    parser.add_argument("--steps",default=330,type=int)
    args=parser.parse_args()
    if not re.fullmatch(r"[a-z0-9_]+",args.version) or args.steps<1:
        parser.error("Use a simple version identifier and at least one step")
    folder=ROOT/"experiments"/args.version
    folder.mkdir(exist_ok=True,parents=True)
    if args.action=="stop":
        (folder/"stop").touch()
        return
    preflight(folder)
    if args.action=="start":
        handle=lock(ROOT)
        if not handle:
            raise RuntimeError("Another refinement queue is active")
        with handle:
            src=freeze(folder)
        env=dict(os.environ,PYTHONIOENCODING="utf-8",TMP=str(ROOT),TEMP=str(ROOT),
                 OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
        with (folder/"queue.log").open("ab") as log:
            proc=subprocess.Popen([sys.executable,"-B",str(src/"refine_suite.py"),"run",
                                   "--version",args.version,"--steps",str(args.steps)],
                                  creationflags=subprocess.CREATE_NO_WINDOW,
                                  stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env)
        print(proc.pid,folder/"index.html")
        return
    handle=lock(ROOT)
    if not handle:
        raise RuntimeError("Another queue is active")
    with handle:
        import ctypes
        device=os.environ.get("CUDA_VISIBLE_DEVICES")
        throttle(2)
        if device is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES",None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"]=device
        (folder/"stop").unlink(missing_ok=True)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            names=[u.name for u in select(discover(ASSETS),None,None,None)]
            # Expose family-specific failures early.
            early=["shortsword","villager_lumber","bowman","villager_forager","chariot",
                   "gazelle","cavalry","ballista","villager_farmer_carry","axeman"]
            ordered=[x for x in early if x in names]+[x for x in names if x not in early]
            run(folder,ordered,HERE,args.steps)
        finally:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__=="__main__":
    main()