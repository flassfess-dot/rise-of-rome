"""Build the single-skinned villager and optionally render a synchronized comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from rig_fit import fit
from rig_texture import bake_shared
from rig_weights import refine

HERE=Path(__file__).resolve().parent


def build(cycle, output, cache, blender=None, ffmpeg="ffmpeg"):
    cycle,output,cache=cycle.resolve(),output.resolve(),cache.resolve()
    source=json.loads((cycle/"cycle.json").read_text(encoding="utf-8"))
    input_hashes=[p["model_sha256"] for p in source["phases"]]
    model=output/"villager-rig.glb"
    if output.exists():
        info=json.loads((output/"fit.json").read_text(encoding="utf-8"))
        if (info["source_sha256"]!=input_hashes or info.get("shared_texture",{}).get("phases")!=source["frames"]
                or info["glb_sha256"]!=hashlib.sha256(model.read_bytes()).hexdigest()):
            raise ValueError("This output belongs to a different or incomplete rig. Choose a fresh directory.")
    else:
        output.parent.mkdir(exist_ok=True,parents=True)
        with TemporaryDirectory(dir=output.parent,prefix=".fit-rig-") as tmp:
            tmp=Path(tmp)
            fit(cycle,cache,tmp/"motion")
            refine(cycle,cache,tmp/"motion",tmp/"skin")
            bake_shared(cycle,cache,tmp/"skin",tmp/"final")
            (tmp/"final").rename(output)
    print(model,flush=True)
    if blender is None:
        return
    rendered=output/"rendered"
    if rendered.exists():
        info=json.loads((rendered/"render.json").read_text(encoding="utf-8"))
        if info["model_sha256"]!=hashlib.sha256(model.read_bytes()).hexdigest() or not (output/"villager-rig.blend").is_file():
            raise ValueError("Existing renders or editable scene do not match this rig.")
    else:
        subprocess.run([str(blender.resolve()),"--background","--factory-startup","--threads","4",
                        "--python-exit-code","1","--python",str(HERE/"render_rig.py"),"--",str(cycle),str(output)],check=True)
    from rig_review import compare, make_movie
    compare(cycle,output)
    make_movie(cycle,output,ffmpeg)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cycle",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--cache",type=Path,default=HERE.parents[1]/".tools/ror_reconstruction/rig-observations")
    parser.add_argument("--blender",type=Path,help="Also render the registered comparisons and editable .blend")
    parser.add_argument("--ffmpeg",default="ffmpeg")
    args=parser.parse_args()
    build(args.cycle,args.output,args.cache,args.blender,args.ffmpeg)


if __name__=="__main__":
    main()
