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
        extra=("correction.npz","corrective.json")
        if (any(f in data["hashes"] or (folder/f).is_file() for f in extra) or
                "corrective" in json.loads((folder/"geometry.json").read_bytes())):
            if (not all(sha(folder/f)==data["hashes"][f] for f in extra) or
                    "corrective" not in json.loads((folder/"geometry.json").read_bytes())):
                return False
        if (folder/"corrective.json").is_file():
            metadata=json.loads((folder/"corrective.json").read_bytes())
            if not isinstance(metadata,dict):return False
            for key in ("openings","standing"):
                path=folder/(key+".npz")
                if (key in metadata)!=path.is_file():return False
                if key in metadata:
                    info=metadata[key]
                    if (info["output"]!=data["hashes"]["walk.glb"] or
                            sha(path)!=info["remap"]):return False
        return (all(sha(folder/f)==data["hashes"][f] for f in ("walk.glb","compare.mp4","scores.json","geometry.json"))
                and (folder/"worst.png").is_file() and (folder/"old-worst.png").is_file()
                and (not (folder/"feature.json").is_file() or (folder/"detail.json").is_file())
                and (not (folder/"drums.json").is_file() or (folder/"disc_match.json").is_file())
                and (not (folder/"axle.json").is_file() or ((folder/"wheels.json").is_file()
                     and "rolling" in json.loads((folder/"geometry.json").read_bytes())
                     and (data["name"]!="scythed_chariot" or (folder/"separation.json").is_file())))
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


def source_cases(version,cases,roster):
    parents={}
    for entry in cases:
        fields=entry.split("/")
        if len(fields)!=2 or not all(re.fullmatch(r"[a-z0-9_]+",s) for s in fields):
            raise ValueError(f"Expected version/unit for {entry}")
        parent,name=fields
        if parent==version or name in parents or name not in roster:
            raise ValueError(f"Invalid source or duplicate unit in {entry}")
        parents[name]=parent
    return parents


def adaptive_flags(folder,name):
    """Use only the plain surface/limb solver. Dedicated components have their own constraints."""
    if any((folder/f).is_file() for f in ("basket.json","feature.json","axle.json","wheels.json","oars.json","drums.json","correction.npz","corrective.json")):
        raise ValueError(f"Use the component solver for {name}")
    bones=json.loads((folder/"geometry.json").read_bytes())["bones"]
    flags=["--debris","--mend","--settle"]
    if bones<252:flags+=["--controls",str(min(108,252-bones))]
    if name.startswith("villager_") and "_carry" in name:
        flags+=["--balance","16"]
    return flags


def require_plain_surface(folder):
    if any((folder/f).is_file() for f in ("oars.json","drums.json","axle.json","feature.json","wheels.json","correction.npz","corrective.json")):
        raise ValueError(f"{folder.name} needs a dedicated component solver")


def precise_flags(folder,family=False):
    """Select the bounded single-pass profile only for verified plain 30/45-phase rigs."""
    from refine_dense import rest_count,result
    rigid=family and any((folder/f).is_file() for f in ("basket.json","feature.json","axle.json"))
    if rigid:
        from refine_attachment import layout
        layout(folder)
    else:
        require_plain_surface(folder)
        if (folder/"basket.json").is_file():raise ValueError("Requires a rigid carried-object constraint")
    rec=json.loads((folder/"report.json").read_bytes())
    geo=json.loads((folder/"geometry.json").read_bytes())
    count=rec["registration"]["period"]
    digest=rec["hashes"]["walk.glb"]
    root=folder.parent.parent
    rest=rest_count(root,rec["topology"],digest)
    audit=result(root,digest,geo["crossing_pairs"],rest)
    if rest or not audit or audit["substeps"]!=16 or audit["total"]:
        raise ValueError(f"Requires a clean dense replay for {folder.name}")
    if count not in (30,45) or len(geo["crossing_pairs"])!=4*count:
        raise ValueError("Unexpected cycle for this precision profile")
    import numpy as np
    # A single edge bisection adds at most one vertex for each undirected edge.
    with np.load(folder/"surface.npz",allow_pickle=False) as surface:
        budget=len(surface["v"])+3*len(surface["f"])//2
    if family:
        with np.load(folder/"surface.npz",allow_pickle=False) as surface:
            v,f=surface["v"],surface["f"]
            flags=family_flags(folder.name,rigid)
            length=float(flags[flags.index("--subdivide")+1])
            edges=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
            a,b=np.unique(np.sort(edges,axis=1),axis=0).T
            split=np.linalg.norm(v[a]-v[b],axis=1)>=length
            if (folder/"axle.json").is_file():
                with np.load(folder/"skin.npz",allow_pickle=False) as rig:
                    fixed=np.flatnonzero(np.isin(rig["names"],["Wheel.R","Wheel.L","Detail.Frame"]))
                    locked=(np.isin(rig["ids"],fixed)&(rig["weights"]>.9999)).any(1)
                split&=~(locked[a]|locked[b])
            budget=len(v)+np.count_nonzero(split)
        if budget>56000:raise ValueError(f"Use an individual edge budget for {budget} vertices")
        return flags
    if budget>50000:raise ValueError("Use an individual edge budget for this mesh")
    return ["--queue","--knots","24","--subdivide","0.80","--tolerance","0.073",
            "--strict","--weight","0.022","--focus","0.13","--rate","0.0034","--maximum","0.67"]


def family_flags(name,rigid):
    cart=name in ("chariot","chariot_archer","scythed_chariot")
    carry=name.endswith(("_carry","_carry_stone","_carry_gold")) and not rigid
    if cart and not rigid:raise ValueError("No axle report")
    length="2.32" if name=="scythed_chariot" else "2.05" if cart else "1.15" if carry else "1.28"
    return ["--queue","--knots","24","--subdivide",length,"--tolerance",".08" if carry else ".074",
            "--strict","--weight",".019","--focus",".99" if carry else ".16","--rate",".005",
            "--maximum","1." if carry or cart else ".95","--attached" if rigid else "--rich"]


def worker_command(src,version,name,steps,parent=None,folds=False,adaptive=False,dense=False,crease=False,precise=False,family=False,coverage=False):
    if family and not precise:raise ValueError("Family mode requires a precision pass")
    base=[sys.executable,"-B"]
    if dense and (not parent or adaptive):raise ValueError("Dense mode needs a compatible continuation")
    if coverage:
        if not dense or folds or crease or precise or steps<=0:raise ValueError("Invalid sample refinement")
        return base+[str(src/"refine_coverage.py"),"--version",version,"--steps",str(steps),
                     "--queue",parent+"/"+name]
    if precise:
        if not dense or folds or crease or steps<=0:raise ValueError("Incompatible precision pass")
        flags=precise_flags(ROOT/"experiments"/parent/name,family=family)
        return base+[str(src/"refine_deform.py"),"--version",version,"--steps",str(steps)]+flags+[parent+"/"+name]
    if crease:
        if not dense or folds or steps<=0:raise ValueError("Invalid UV-preserving pass")
        require_plain_surface(ROOT/"experiments"/parent/name)
        return base+[str(src/"refine_crease.py"),"--version",version,"--steps",str(steps),
                     "--queue",parent+"/"+name]
    if dense and (ROOT/"experiments"/parent/name/"basket.json").is_file():steps=0
    args=[name,"--version",version,"--steps",str(steps)]
    if adaptive and (not parent or not folds or steps<=0):raise ValueError("Invalid adaptive pass")
    if parent and name in {"chariot","chariot_archer","scythed_chariot"}:
        if adaptive:raise ValueError("Use the carriage solver")
        flags=[] if steps and not dense else ["--rim-steps","0"]
        if dense:flags+=["--substeps","16","--all-phases"]
        return base+[str(src/"refine_carriage.py")]+args+["--parent",parent]+flags
    if parent:
        flags=["--folds"] if folds else []
        if dense:
            flags+=["--rest","--substeps","16","--all-phases"]
            if steps:flags+=["--settle","--balance","12"]
            if not (ROOT/"experiments"/parent/name/"basket.json").is_file():flags+=["--ease"]
        if adaptive:flags+=adaptive_flags(ROOT/"experiments"/parent/name,name)
        return base+[str(src/"refine_polish.py")]+args+["--parent",parent,"--export"]+flags
    if folds:raise ValueError("Expected a verified parent for fold repair")
    from refine_carried import SUPPORTED
    if name in SUPPORTED:
        return base+[str(src/"refine_basket.py")]+args+["--polish","260","--export"]
    if name in {"chariot","chariot_archer","scythed_chariot"}:
        flags=["--horse"]
        if name=="scythed_chariot":flags.append("--separate")
        return base+[str(src/"refine_wheels.py")]+args+flags
    if name in {"bowman","composite_bowman","improved_bowman"}:
        return base+[str(src/"refine_thin.py")]+args
    flags=["--centred","--export"]
    if name=="cavalry":flags.append("--horse")
    return base+[str(src/"refine_tune.py")]+args+flags


def gallery_order(current,version):
    versions=list(current["versions"])
    candidates=list(current.get("candidates",[]))
    if version in versions:raise ValueError("An active queue cannot be a manually approved version")
    if version not in candidates:candidates.append(version)
    return versions,candidates


def refresh_gallery(folder):
    from refine_review import build
    current=json.loads((folder.parent/"review.json").read_bytes())
    versions,candidates=gallery_order(current,folder.name)
    build(versions,candidates,batch=folder.name,baseline=current.get("baseline"))


def run(folder,units,src,steps,parents=None,folds=False,gallery=False,adaptive=False,dense=False,crease=False,precise=False,family=False,coverage=False):
    parents=parents or {}
    status=dict(pid=os.getpid(),queue=units,done=[],failed=[],current="",version=folder.name,steps=steps,parents=parents,folds=folds,gallery=gallery,adaptive=adaptive,dense=dense,crease=crease,precise=precise,family=family,coverage=coverage)
    def update(msg):
        status.update(status=msg,time=datetime.now().isoformat(timespec="seconds"))
        save(folder/"status.json",status)
        try:
            page(folder,status)
        except (PermissionError,ValueError,KeyError) as exc:
            print("Review page busy or incomplete",exc,flush=True)
        if gallery and (msg=="Проверено" or not status["current"]):
            try:
                refresh_gallery(folder)
                status.pop("gallery_error",None)
            except Exception as exc:
                # The per-unit signed results remain independently reviewable.
                status["gallery_error"]=str(exc)
                print("Gallery update failed",exc,flush=True)
            save(folder/"status.json",status)
        print(status["time"],msg,status["current"],flush=True)
    def complete(name,reused=False):
        if dense:
            update("Между кадрами")
            dest=folder/name
            with (dest/"run.log").open("ab") as log:
                check=subprocess.run([sys.executable,"-B",str(src/"refine_dense.py"),"--steps","16",
                                      folder.name+"/"+name],stdin=subprocess.DEVNULL,stdout=log,
                                     stderr=subprocess.STDOUT,creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            if check.returncode:
                status["failed"].append(name)
                update("Ошибка проверки движения")
                return
        if coverage:
            update("Повторная проверка движения")
            with (dest/"run.log").open("ab") as log:
                check=subprocess.run([sys.executable,"-B",str(src/"refine_motion.py"),"--limit","0",
                                      folder.name+"/"+name],stdin=subprocess.DEVNULL,stdout=log,
                                     stderr=subprocess.STDOUT,creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            from refine_motion import result as motion_result
            report=json.loads((dest/"report.json").read_bytes())
            proof=None if check.returncode else motion_result(folder.parent,report["hashes"]["walk.glb"],
                                                               report["registration"]["period"])
            if not proof or proof["partial"] or proof["hits"]:
                status["failed"].append(name)
                update("Не прошла проверка между фазами")
                return
        status["done"].append(name)
        update("Контрольные суммы совпали" if reused and not dense else "Проверено")

    update("Проверка")
    for name in units:
        if (folder/"stop").exists():
            break
        preflight(folder)
        dest=folder/name
        status["current"]=name
        if verified(dest):
            complete(name,reused=True)
            continue
        if (dest/"report.json").exists():
            status["failed"].append(name)
            update("Неполный комплект, исходные файлы оставлены на месте")
            continue
        dest.mkdir(exist_ok=True,parents=True)
        update("В работе")
        argv=worker_command(src,folder.name,name,steps,parents.get(name),folds,adaptive,dense,crease,precise,family,coverage)
        with (dest/"run.log").open("ab") as log:
            result=subprocess.run(argv,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                                  creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
        if result.returncode or not verified(dest):
            status["failed"].append(name)
            update("Ошибка сборки")
        else:
            complete(name)
    status["current"]=""
    update("Остановлено" if (folder/"stop").exists() else
           "Завершено с ошибками" if status["failed"] else "Завершено")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("start","run","stop"))
    parser.add_argument("--version",required=True)
    parser.add_argument("--steps",default=330,type=int)
    parser.add_argument("--gallery",action="store_true",help="Rebuild the existing local review with this queue as a candidate")
    parser.add_argument("--dense",action="store_true",help="Refit and audit a continuation at 16 samples per interval")
    parser.add_argument("--crease",action="store_true",help="Preserve the atlas coordinates and rig during a dense pass")
    parser.add_argument("--family",action="store_true",help="Refine plain rigs and rigs with supported rigid components, with a robust shared texture")
    parser.add_argument("--coverage",action="store_true",help="Refine checked spline controls against native silhouettes and verify at 128 samples per phase")
    parser.add_argument("--precise",action="store_true",help="Refine edges and fit smooth skinned shape corrections on verified clean clips")
    parser.add_argument("--adaptive",action="store_true",help="Continue plain rigs with local topology repair and adaptive surface joints")
    parser.add_argument("--folds",action="store_true",help="Local correction of existing bindings in a continuation")
    parser.add_argument("--from-cases",nargs="+",default=[],metavar="VERSION/UNIT",
                        help="Continue from verified rigs in this order")
    args=parser.parse_args()
    if args.coverage:
        if args.steps<=0 or args.folds or args.crease or args.precise or args.family:
            parser.error("--coverage requires a separate continuation on corrected rigs")
        args.dense=True
    if args.family:args.precise=True
    if args.precise:
        if args.steps<=0 or args.folds or args.crease:parser.error("--precise needs positive steps without --folds or --crease")
        args.dense=True
    if args.crease:
        if args.steps<=0 or args.folds:parser.error("--crease needs positive steps without --folds")
        args.dense=True
    if args.dense and args.adaptive:parser.error("Use --dense or --adaptive in separate passes")
    if args.adaptive:
        if args.steps<=0:parser.error("--adaptive needs a positive step count")
        args.folds=True
    if not re.fullmatch(r"[a-z0-9_]+",args.version) or args.steps<int(not (args.folds or args.dense)):
        parser.error("Use a simple version identifier and a positive step count (zero allowed with --folds or --dense)")
    folder=ROOT/"experiments"/args.version
    folder.mkdir(exist_ok=True,parents=True)
    if args.action=="stop":
        (folder/"stop").touch()
        return
    preflight(folder)
    if (args.folds or args.dense) and not (args.from_cases or (folder/"continue.json").is_file()):
        parser.error("This mode requires --from-cases or a saved plan")
    if args.action=="start":
        handle=lock(ROOT)
        if not handle:
            raise RuntimeError("Another refinement queue is active")
        with handle:
            if args.gallery:
                gallery_order(json.loads((folder.parent/"review.json").read_bytes()),folder.name)
            if args.from_cases or (folder/"continue.json").is_file():
                names=[u.name for u in select(discover(ASSETS),None,None,None)]
                parents=source_cases(args.version,args.from_cases,names)
                plan=folder/"continue.json"
                if plan.is_file():
                    previous=json.loads(plan.read_bytes())
                    if ((args.from_cases and args.from_cases!=previous["cases"]) or
                        args.steps!=previous["steps"] or args.folds!=previous.get("folds",False) or
                        args.adaptive!=previous.get("adaptive",False) or args.dense!=previous.get("dense",False) or
                        args.crease!=previous.get("crease",False) or args.precise!=previous.get("precise",False) or
                        args.family!=previous.get("family",False) or args.coverage!=previous.get("coverage",False)):
                        raise RuntimeError("The continuation plan changed. Use a new version.")
                else:
                    if (folder/"source.json").exists():
                        raise RuntimeError("Start a continuation in a new version")
                    for name,v in parents.items():
                        src=folder.parent/v/name
                        if not verified(src) or not (src/"skin.npz").is_file():
                            raise RuntimeError(f"Incomplete source {v}/{name}")
                        if args.coverage:
                            from refine_motion import result as motion_result
                            report=json.loads((src/"report.json").read_bytes())
                            proof=motion_result(folder.parent,report["hashes"]["walk.glb"],report["registration"]["period"])
                            if not proof or proof["partial"] or proof["hits"] or not (src/"correction.npz").is_file():
                                raise RuntimeError(f"Requires a complete high-rate check for {name}")
                            meta=json.loads((src/"corrective.json").read_bytes())
                            if any(t in meta for t in ("attachment","surface_patch","stride","retained")):
                                raise RuntimeError(f"Requires dedicated protection for {name}")
                        elif (src/"correction.npz").is_file():raise RuntimeError("Resume from the original rig in parent.json")
                        if args.adaptive:adaptive_flags(src,name)
                        if args.crease:require_plain_surface(src)
                        if args.precise:precise_flags(src,family=args.family)
                        if (src/"drums.json").is_file():raise RuntimeError("Use refine_drums.py for a rolling rig")
                        if (src/"oars.json").is_file():raise RuntimeError("Use refine_rowing.py for a rowing rig")
                        if args.steps and not args.dense and (src/"basket.json").is_file():
                            raise RuntimeError("Use zero steps and --folds to preserve the basket")
                    save(plan,dict(cases=args.from_cases,steps=args.steps,folds=args.folds,adaptive=args.adaptive,dense=args.dense,crease=args.crease,precise=args.precise,family=args.family,coverage=args.coverage))
            src=freeze(folder)
        env=dict(os.environ,PYTHONIOENCODING="utf-8",TMP=str(ROOT),TEMP=str(ROOT),
                 OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
        with (folder/"queue.log").open("ab") as log:
            proc=subprocess.Popen([sys.executable,"-B",str(src/"refine_suite.py"),"run",
                                   "--version",args.version,"--steps",str(args.steps)]+(["--folds"] if args.folds else [])+
                                   (["--dense"] if args.dense else [])+(["--crease"] if args.crease else [])+(["--precise"] if args.precise else [])+(["--adaptive"] if args.adaptive else [])+(["--gallery"] if args.gallery else [])+(["--family"] if args.family else [])+(["--coverage"] if args.coverage else []),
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
            parents={}
            plan=folder/"continue.json"
            if plan.is_file():
                config=json.loads(plan.read_bytes())
                if (config["steps"]!=args.steps or config.get("folds",False)!=args.folds or
                    config.get("adaptive",False)!=args.adaptive or config.get("dense",False)!=args.dense or
                    config.get("crease",False)!=args.crease or config.get("precise",False)!=args.precise or
                    config.get("family",False)!=args.family or config.get("coverage",False)!=args.coverage):
                    raise ValueError("Options differ from the saved plan")
                parents=source_cases(folder.name,config["cases"],names)
                ordered=list(parents)
            run(folder,ordered,HERE,args.steps,parents,args.folds,args.gallery,args.adaptive,args.dense,args.crease,args.precise,args.family,args.coverage)
        finally:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__=="__main__":
    main()