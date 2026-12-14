"""Run one local reconstruction at a time. Never modify previous runs or game data."""
import argparse
import ctypes
import secrets
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from night_source import ASSETS, OUTPUT, FAMILIES, discover
from night_worker import BLENDER, HERE, PRODUCTS, VALIDATOR, save, sha
from night_gallery import publish


def select(units, groups, names, limit):
    requested = set(names or [])
    unknown = requested - units.keys()
    if unknown:
        raise ValueError(f"Unknown units: {', '.join(sorted(unknown))}")
    if not groups and not names:
        groups = ["all"]
    chosen = []
    for group in FAMILIES:
        enabled = group in (groups or []) or ("all" in (groups or []) and group != "pilots")
        chosen.extend(u for u in units.values() if u.group == group and (enabled or u.name in requested))
    if not chosen:
        raise ValueError("Empty queue")
    return chosen[:limit]


def preflight(root):
    for exe in ("node", "g++.exe", "ffmpeg", "ffprobe"):
        if not shutil.which(exe):
            raise FileNotFoundError(exe)
    for path in (BLENDER, VALIDATOR/"index.js"):
        if not path.is_file():
            raise FileNotFoundError(path)
    if shutil.disk_usage(root).free < 2*1024**3:
        raise OSError("Осталось меньше 2 ГиБ на диске результатов")


def version():
    inputs = ["night_cpu.cpp", "night_source.py", "night_hull.py", "night_fit.py", "night_check.py",
              "night_review.py", "night_worker.py", "audit_export.py", "audit_mesh.py", "render_cycle.py",
              "render_rig.py", "rig_gltf.py", "orbit.py", "sprites.py", "texture.py"]
    return hashlib.sha256("".join(sha(HERE/name) for name in inputs).encode()).hexdigest()


def task_for(u, code, args):
    hashes = {p.name: sha(p) for p in (u.sheet, *u.palettes)}
    return dict(asdict(u), sheet=str(u.sheet), source=hashes, code=code, samples=args.samples,
                threads=args.threads, nvenc=getattr(args, "nvenc", False))


# This exact transition changed only progress I/O and optional H.264
# encoding. A verified CPU movie and its rig remain valid for either mode.
COMPATIBLE_REPORTS = {
    "e420d231bffe5da11ed4b0c7430b22361d291546fde0b206b7d4d31be210b93e":
        "377b632b7e28b576eb18506a46eda860eb19938f807aba2e87cae5b978f66219",
}


def read_stage(progress, previous):
    try:
        return json.loads(progress.read_bytes())["stage"]
    except (OSError, ValueError, KeyError, TypeError):
        # The worker may be replacing this advisory file. Poll again later.
        return previous


def cached(folder, task):
    try:
        report = json.loads((folder/"report.json").read_bytes())
        if report["code"] != task["code"] and COMPATIBLE_REPORTS.get(task["code"]) != report["code"]:
            return False
        if not all(report[key] == value for key, value in task.items() if key not in ("threads", "nvenc", "code")):
            return False
        return all(sha(folder/f) == report["hashes"][f] for f in PRODUCTS)
    except (OSError, KeyError, TypeError, ValueError):
        return False


def lock(root):
    handle = (root/"queue.lock").open("a+b")
    try:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        return handle
    except OSError:
        handle.close()
        return None


def execute(args, chosen, root):
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    job = dict(pid=os.getpid(), request=os.environ.get("ROR_START_ID"), run=stamp, queue=[u.name for u in chosen], total=len(chosen),
               done=0, skipped=0, errors=0, status="Запуск", current="", threads=args.threads,
               nvenc=getattr(args, "nvenc", False))
    code = version()
    for flag in ("pause", "stop"):
        (root/flag).unlink(missing_ok=True)

    def update(status):
        job.update(status=status, time=datetime.now().isoformat(timespec="seconds"))
        save(root/"status.json", job)
        try:
            publish(root, job)
        except PermissionError as exc:
            # An open HTML preview must not abort the reconstruction.
            print(f"Gallery busy, retry on next update: {exc}", flush=True)
        print(job["time"], job["current"], status, flush=True)

    update("Проверка окружения")
    try:
        for unit in chosen:
            if (root/"stop").exists():
                break
            preflight(root)
            job["current"] = unit.name
            parent = root/"runs"/unit.name
            folder = parent/stamp
            try:
                task = task_for(unit, code, args)
            except OSError:
                # The sheet might have become unavailable since discovery.
                folder.mkdir(parents=True)
                save(folder/"task.json", dict(name=unit.name, group=unit.group))
                (folder/"run.log").write_text(traceback.format_exc(), encoding="utf-8")
                job["errors"] += 1
                save(parent/"latest.json", dict(run=stamp, state="failed"))
                update("Не удалось прочитать исходный файл")
                continue
            if not args.force and parent.exists():
                hit = next((p for p in sorted(parent.iterdir(), reverse=True) if cached(p, task)), None)
                if hit:
                    job["skipped"] += 1
                    save(parent/"latest.json", dict(run=hit.name, state="ready"))
                    update("Проверено по SHA-256")
                    continue
            folder.mkdir(parents=True)
            save(folder/"task.json", task)
            save(parent/"latest.json", dict(run=stamp, state="running"))
            update("Запуск обработки")
            with (folder/"run.log").open("wb") as log:
                process = subprocess.Popen([sys.executable, "-B", str(HERE/"night_worker.py"), str(folder)],
                                           stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                           env=dict(os.environ, PYTHONIOENCODING="utf-8"),
                                           creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
                last_stage = "Запуск обработки"
                while process.poll() is None:
                    last_stage = read_stage(folder/"progress.json", last_stage)
                    stage = last_stage
                    if (root/"pause").exists():
                        stage = "Пауза · после текущего этапа"
                    if (root/"stop").exists():
                        stage = "Остановка · после текущего этапа"
                    if stage != job["status"]:
                        update(stage)
                    time.sleep(.8)
            if process.returncode == 75:
                save(parent/"latest.json", dict(run=stamp, state="stopped"))
                break
            if process.returncode or not cached(folder, task):
                job["errors"] += 1
                save(parent/"latest.json", dict(run=stamp, state="failed"))
                update("Ошибка · см. журнал")
                continue
            job["done"] += 1
            save(parent/"latest.json", dict(run=stamp, state="ready"))
            update("Готово")
        job["current"] = ""
        update("Остановлено" if (root/"stop").exists() else
               "Завершено с ошибками" if job["errors"] else "Завершено")
        return int(bool(job["errors"]))
    except BaseException as exc:
        update(f"Прервано · {exc}")
        raise


def menu():
    options = [key for key in FAMILIES if key != "pilots"]
    while True:
        print("\n  RoR   /   Фоновая реконструкция на CPU\n")
        print("  1   Все новые семейства")
        for i, family in enumerate(options, 2):
            print(f"  {i}   {FAMILIES[family]}")
        print("  8   Открыть галерею\n")
        print("  P   Пауза       R   Продолжить       S   Остановить")
        print("  Q   Закрыть меню и оставить очередь работать")
        print("\n  Выберите действие   ", end="", flush=True)
        key = msvcrt.getwch().lower()
        print(key)
        key = {"з": "p", "к": "r", "ы": "s", "й": "q"}.get(key, key)
        if key in ("q", "\x03", "\x1b"):
            return 0
        if key == "8":
            page = OUTPUT/"index.html"
            if page.exists():
                os.startfile(page)
            else:
                print("Галерея появится после запуска.")
            continue
        if key in "1234567":
            args = ["start"]
            if key != "1":
                args.extend(["--family", options[int(key)-2]])
        elif key in ("p", "r", "s"):
            args = [{"p": "pause", "r": "resume", "s": "stop"}[key]]
        else:
            continue
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), *args])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "run", "menu", "list", "status", "pause", "resume", "stop"),
                        default="start", nargs="?")
    parser.add_argument("--family", choices=["all", *FAMILIES], action="append")
    parser.add_argument("--unit", action="append")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--threads", type=int, choices=[1, 2, 4], default=2)
    parser.add_argument("--samples", type=int, choices=[1, 2, 4, 8, 16], default=4)
    parser.add_argument("--nvenc", action="store_true", help="Use NVIDIA H.264 with automatic CPU fallback")
    parser.add_argument("--allow-sleep", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--assets", type=Path, default=ASSETS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.action == "menu":
        return menu()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    root = args.output.resolve()
    root.mkdir(exist_ok=True, parents=True)
    if args.action in ("status", "pause", "resume", "stop"):
        idle = lock(root)
        if idle:
            idle.close()
        if args.action == "status":
            print("Idle" if idle else "Running")
            if (root/"status.json").exists():
                print((root/"status.json").read_text(encoding="utf-8"))
            return 0
        if idle:
            print("Нет активной очереди")
            return 0
        if args.action == "resume":
            (root/"pause").unlink(missing_ok=True)
        else:
            (root/args.action).touch()
        print({"pause": "Пауза после текущего этапа", "resume": "Продолжаю",
               "stop": "Остановка после текущего этапа"}[args.action])
        return 0
    chosen = select(discover(args.assets), args.family, args.unit, args.limit)
    if args.action == "list":
        for u in chosen:
            print(f"{u.group:10} {u.name:30} 32 x {u.frames:2}   {u.ms:.3f} ms")
        print(f"{len(chosen)} units / {sum(32*u.frames for u in chosen)} frames")
        return 0
    handle = lock(root)
    if not handle:
        print("Очередь уже запущена", file=sys.stderr)
        return 2
    if args.action == "start":
        handle.close()
        preflight(root)
        argv = sys.argv[1:]
        if "start" in argv:
            argv.remove("start")
        request = secrets.token_hex(12)
        with (root/"queue.log").open("ab") as log:
            process = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), "run", *argv],
                                       creationflags=subprocess.CREATE_NO_WINDOW,
                                       stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                       env=dict(os.environ, PYTHONIOENCODING="utf-8", ROR_START_ID=request))
        for _ in range(60):
            if process.poll() is not None:
                return process.returncode
            status = root/"status.json"
            state = json.loads(status.read_bytes()) if status.exists() else {}
            if state.get("request") == request:
                print(f"PID {state['pid']} / {len(chosen)} объектов / {root/'index.html'}")
                return 0
            time.sleep(.2)
        raise TimeoutError(f"Check {root/'queue.log'}")
    with handle:
        # Keep the system awake only for this run. The display can turn off.
        if not args.allow_sleep and not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):
            print("Warning: could not request wakefulness", file=sys.stderr)
        try:
            return execute(args, chosen, root)
        finally:
            if not args.allow_sleep:
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)