"""Resume a sequential pass over eligible rigs. Do not select or replace the published GLBs."""
import argparse
import gc
import json
import time
import traceback

import torch

from night_worker import sha
from refine_asset_diagnose import entries
from refine_cart_views import light
from refine_silhouette_fit import fit,read
from refine_silhouette_export import export
from refine_source import ASSETS,discover,output_folder


def save_state(path,state):
    work=path.with_suffix(".tmp")
    work.write_text(json.dumps(state,indent=2,ensure_ascii=False),encoding="utf-8")
    work.replace(path)


def run(args):
    units=discover(ASSETS)
    file,rows=entries(args.baseline)
    prior={r[0]:r for r in entries(args.previous)[1]} if args.previous else {}
    missing=set(args.names)-{row[0] for row in rows}
    if missing:raise ValueError(f"Unknown units {missing}")
    plan=[]
    for row in rows:
        name=row[0]
        if args.names and name not in args.names:continue
        if args.previous and ("chariot" in name or name in ("artifact","trireme","crocodile","stone_thrower")):
            if name in args.names:raise ValueError("Not a phase-refinement rig: "+name)
            continue
        parent=output_folder(row[1],name)
        if args.phase=="export" and not (output_folder(args.fit,name)/"fit.json").exists():continue
        if args.phase=="fit" and args.exclude and (output_folder(args.exclude,name)/"fit.json").exists():continue
        if (parent/"report.json").is_file() and not (parent/"correction.npz").is_file():
            print("needs separate rig pass",name,flush=True)
            continue
        plan.append(row)
    if not plan:raise ValueError("No compatible tasks")
    folder=output_folder(args.output or args.fit,"progress").parent
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/(args.run_name+".json")
    if output_folder(args.run_name,"progress").parent.name!=args.run_name:raise ValueError("Unsafe run id")
    state=dict(source=sha(file),settings=vars(args),plan=[r[0] for r in plan],results={})
    if path.exists():
        existing=read(path)
        if any(state[k]!=existing[k] for k in ("source","settings","plan")):
            raise ValueError("Mixed batch recipes")
        state=existing
    save_state(path,state)
    print("Queue",args.phase,len(plan),state["plan"],flush=True)
    for i,row in enumerate(plan):
        name=row[0]
        start=time.monotonic()
        solution=output_folder(args.fit,name)
        dest=solution if args.phase=="fit" else output_folder(args.output,name)
        marker=dest/("fit.json" if args.phase=="fit" else "result.json")
        state["active"]=name
        save_state(path,state)
        try:
            if not dest.exists():
                if args.phase=="fit":
                    fit(row,units[name],solution,args.steps,args.cap,margin=args.margin,
                        previous=prior[name] if args.previous else None,smoothing=args.smoothing)
                else:
                    export(row,units[name],solution,dest,args.temporal)
            proof=read(marker)
            if proof["source"]!=row[-1]:raise ValueError("Different source")
            if args.phase=="fit":
                if (proof["correction"]!=sha(dest/"correction.npz") or proof["steps"]!=args.steps
                        or proof["cap"]!=args.cap or proof.get("smoothing",0.)!=args.smoothing
                        or proof.get("margin",.0007)!=args.margin
                        or proof.get("phase_reference",{}).get("digest")!=
                        (prior[name][-1] if args.previous else None)):raise ValueError("Stale fit")
            elif (proof["texture"].get("temporal_weight")!=args.temporal or proof["fit"]!=sha(solution/"fit.json")
                    or any(sha(dest/f)!=h for f,h in proof["files"].items())):
                raise ValueError("Stale export")
            state["results"][name]=dict(status="checked",sha=sha(marker),seconds=proof["seconds"])
        except (ValueError,RuntimeError,OSError) as exc:
            state["results"][name]=dict(status="review",message=str(exc),trace=traceback.format_exc())
            print("Needs review",name,str(exc)[-340:],flush=True)
        finally:
            gc.collect()
            torch.cuda.empty_cache()
        state["active"]=None
        save_state(path,state)
        print(i+1,len(plan),name,state["results"][name]["status"],round(time.monotonic()-start,1),flush=True)
    review=[k for k,v in state["results"].items() if v["status"]!="checked"]
    print("Queue complete",args.phase,len(plan)-len(review),review,flush=True)
    if review:raise SystemExit(2)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("fit","export"))
    parser.add_argument("baseline")
    parser.add_argument("fit")
    parser.add_argument("run_name")
    parser.add_argument("names",nargs="*")
    parser.add_argument("--previous")
    parser.add_argument("--smoothing",type=float,default=0.)
    parser.add_argument("--margin",type=float,default=.0007)
    parser.add_argument("--steps",type=int,default=300)
    parser.add_argument("--cap",type=float,default=.48)
    parser.add_argument("--output")
    parser.add_argument("--exclude")
    parser.add_argument("--temporal",type=float)
    opts=parser.parse_args()
    if opts.temporal is not None and (opts.phase!="export" or not 0.<opts.temporal<=2.):
        parser.error("Check temporal weight and export phase")
    if not 0<=opts.smoothing<=40. or (opts.smoothing and not opts.previous):parser.error("Check smoothing")
    if not 0<=opts.margin<=.01 or (opts.previous and opts.phase!="fit"):parser.error("Check fit options")
    if (opts.phase=="export")!=bool(opts.output) or not 0<opts.cap<1 or opts.steps<10:
        parser.error("Supply --output for export only and valid fit bounds")
    light()
    run(opts)