"""One isolated job, with cooperative pause points between expensive operations."""
from pathlib import Path
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import time

from night_source import TOOLS, Sequence, Unit

HERE = Path(__file__).resolve().parent
VALIDATOR = TOOLS / "villager-qa/khronos/node_modules/gltf-validator"
BLENDER = TOOLS / "villager-pixal3d/render/blender-4.5.9-windows-x64/blender.exe"
PRODUCTS = ("walk.glb", "comparison.mp4", "worst.png", "geometry.json", "measurements.json",
            "validation.json", "base-color.png", "issues.png")


def save(path, data):
    text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    swap = path.with_suffix(".tmp")
    for attempt in range(6):
        try:
            swap.write_text(text, encoding="utf-8")
            swap.replace(path)
            return
        except PermissionError:
            # Even an atomic rename may collide with a Windows reader.
            if attempt == 5:
                raise
            time.sleep(.025 * 2**attempt)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def throttle(threads):
    # Set before numerical imports. Also inherited by the compiler, Node,
    # Blender and FFmpeg. Use alternating logical processors when possible.
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    mask, system = ctypes.c_size_t(), ctypes.c_size_t()
    proc = ctypes.c_void_p(-1)
    if not k.GetProcessAffinityMask(proc, ctypes.byref(mask), ctypes.byref(system)):
        raise ctypes.WinError(ctypes.get_last_error())
    choices = [1 << i for i in reversed(range(mask.value.bit_length())) if mask.value & 1 << i]
    allowed = sum((choices[::2]+choices[1::2])[:threads])
    if not k.SetProcessAffinityMask(proc, ctypes.c_size_t(allowed)) or not k.SetPriorityClass(proc, 0x4000):
        raise ctypes.WinError(ctypes.get_last_error())
    return allowed


def warnings(stats):
    messages = []
    topo = stats["topology"]
    if stats["extra"]:
        messages.append(f"Лишние кадры в SLP · {stats['extra']}")
    if stats["validator_errors"] or stats["validator_warnings"]:
        messages.append(f"glTF · ошибок {stats['validator_errors']}, предупреждений {stats['validator_warnings']}")
    if stats["loop_error_m"] > .0001:
        messages.append("Разрыв цикла")
    if topo["boundary_edges"] or topo["edges_over_two_faces"] or topo["rest_area_under_1e-12_m2"]:
        messages.append("Проверить топологию")
    if len(topo["component_vertices"]) > 1:
        messages.append(f"Отдельных частей · {len(topo['component_vertices'])}")
    if stats["worst"] < .80 or stats["mean"] < .88:
        messages.append("Расхождение силуэта")
    if stats["color_error"] > 30:
        messages.append("Расхождение цвета")
    if stats["stretch_p99"] > 1.3 or stats["compression_p01"] < .7:
        messages.append("Деформация сетки")
    if stats["max_pairs"]:
        messages.append(f"Самопересечения · до {stats['max_pairs']} пар")
    return messages


def encode(movie, nvenc, *args):
    if nvenc:
        try:
            print("Encoding H.264 on NVIDIA NVENC", flush=True)
            return movie(*args, nvenc=True), "h264_nvenc"
        except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as exc:
            print(f"NVENC failed: {exc}. Retrying video on CPU.", flush=True)
    return movie(*args), "libx264"


def run(folder):
    task = json.loads((folder/"task.json").read_bytes())
    root = folder.parents[2]
    started = time.monotonic()
    threads = task["threads"]
    mask = throttle(threads)
    os.environ["TMP"] = os.environ["TEMP"] = str(root)
    unit = Unit(task["name"], task["group"], Path(task["sheet"]), task["frames"], task["ms"])

    def tick(stage):
        while (root/"pause").exists() and not (root/"stop").exists():
            time.sleep(.8)
        if (root/"stop").exists():
            sys.exit(75)
        print(f"{time.monotonic()-started:6.1f}  {stage}", flush=True)
        try:
            save(folder/"progress.json", dict(stage=stage))
        except PermissionError as exc:
            print(f"Skipped progress update: {exc}", flush=True)

    tick("Чтение спрайтов")
    from audit_export import validate
    from night_fit import fit
    from night_hull import native, reconstruct
    from night_review import audit, movie, issue_sheet

    lib = native(root)
    seq = Sequence(unit)
    clouds, meta = reconstruct(lib, seq, folder, tick)
    bones = fit(unit, folder, clouds, meta, seq.orbit.meters_per_pixel, tick)
    del clouds
    tick("Проверка Khronos")
    checks = validate(folder/"walk.glb", VALIDATOR, folder/"validation.json")
    tick("Проверка пересечений в Blender")
    subprocess.run([str(BLENDER), "--background", "--factory-startup", "--threads", str(threads),
                    "--python-exit-code", "1", "--python", str(HERE/"night_check.py"), "--",
                    str(folder), str(seq.period), str(unit.ms), str(task["samples"])], check=True)
    geometry = json.loads((folder/"geometry.json").read_bytes())
    hits = geometry.pop("crossing_pairs")
    if len(hits) != seq.period*task["samples"] or bones != geometry["bones"]:
        raise ValueError("Incomplete Blender audit")
    info, scores, data = audit(lib, seq, unit, folder, meta["angle"], tick)
    peak = hits.index(max(hits))/task["samples"]
    issue_sheet(lib, seq, folder, meta["angle"], scores, data, peak)
    length, codec = encode(movie, task.get("nvenc", False), lib, seq, unit, folder,
                           meta["angle"], scores, data, tick, threads)
    stats = dict(**info, **meta, **geometry, encoder=codec, extra=seq.extra, period=seq.period, shift=seq.shift,
                 offset_scores=seq.offset_scores, max_pairs=max(hits), peak=peak, video_frames=length,
                 validator_errors=checks["numErrors"], validator_warnings=checks["numWarnings"],
                 seconds=round(time.monotonic()-started, 1), affinity=mask)
    stats["flags"] = warnings(stats)
    tick("Проверка целостности")
    save(folder/"report.json", dict(**task, stats=stats, hashes={name: sha(folder/name) for name in PRODUCTS}))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())