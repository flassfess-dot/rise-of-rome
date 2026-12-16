"""Cross-check a recorded walk with high-rate Blender sampling before re-colouring."""
import argparse
import shutil

from night_worker import save,sha,throttle
from refine_action_bundle import checked
from refine_fit import Skin
from refine_motion import inspect
from refine_silhouette_export import run_blender
from refine_silhouette_fit import read
from refine_source import ASSETS,discover,output_folder
from refine_waist_sources import UNITS


def confirm(fit,dest,unit):
    report=checked(fit,"fit.json")
    sk=Skin.load(fit/"skin.npz")
    if report["samples"]!=5760 or report["changes"]["influences"]["shared"]:
        raise ValueError("Check prior motion sweep")
    dest.mkdir(exist_ok=False,parents=True)
    for f in ("walk.glb","correction.npz","axle.json","skin.npz","standing.npz"):
        shutil.copyfile(fit/f,dest/f)
    extra=inspect(dest,unit.ms,report["verify"])
    if any(n for _,n in extra):raise ValueError("Additional pose contact "+str(extra))
    print(unit.name,"additional",len(extra),flush=True)
    save(dest/"additional.json",dict(samples=extra))
    run_blender("night_check.py",dest,45,unit.ms,16)
    geo=read(dest/"geometry.json")
    if (len(geo["crossing_pairs"])!=720 or max(geo["crossing_pairs"])
            or geo["topology"]["rest_crossing_pairs"] or geo["loop_error_m"]>1.e-5
            or geo["bones"]!=len(sk.names) or geo["corrective"]["position_error_px"]>.008
            or geo["rolling"]["rigid_error_px"]>.001 or any(geo["rolling"]["max_pairs"])
            or geo["rolling"]["axis_dot"]<.9999):
        raise ValueError("Check Blender import")
    save(dest/"verified.json",dict(fit=sha(fit/"fit.json"),files={p.name:sha(p) for p in dest.iterdir() if p.is_file()}))
    print(unit.name,"poses",len(geo["crossing_pairs"]),geo["bones"],geo["loop_error_m"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("fit")
    parser.add_argument("output")
    parser.add_argument("names",nargs="+",choices=UNITS)
    args=parser.parse_args()
    throttle(1)
    units=discover(ASSETS)
    for name in args.names:
        confirm(output_folder(args.fit,name),output_folder(args.output,name),units[name])