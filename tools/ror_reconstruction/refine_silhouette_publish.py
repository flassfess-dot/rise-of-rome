"""Select complete verified exports only. Compare every frame to one fixed inventory."""
import argparse
import csv
from hashlib import sha256
import io
import json
from zipfile import ZipFile,ZIP_DEFLATED

import numpy as np

from night_worker import save,sha,throttle
from refine_action_retime import times
from refine_asset_diagnose import entries
from refine_source import ASSETS,ROOT,discover,output_folder
from rig_gltf import read_glb

BASE=ROOT/"experiments"


def read(path):
    return json.loads(path.read_bytes())


def metrics(values):
    score,low,color=values.transpose(2,0,1)
    d,p=np.unravel_index(score.argmin(),score.shape)
    return dict(mean=float(score.mean()),lowest=float(score.min()),mae=float(color.mean()),
                legs=float(low[[0,16]].mean()),above=int((score>=.99).sum()),view=int(d),phase=int(p+1))


def evaluate(values):
    if (values.ndim!=4 or values.shape[0]!=32 or values.shape[2:]!=(2,3) or not np.isfinite(values).all()
        or values.min()<0 or values[:,:,:,:2].max()>1 or values[:,:,:,2].max()>255):
        raise ValueError("Invalid frame metrics")
    before,after=(metrics(values[:,:,i]) for i in range(2))
    changes=values[:,:,1]-values[:,:,0]
    change=changes[:,:,0]
    return dict(before=before,after=after,better=int((change>0).sum()),worse=int((change<0).sum()),
                worst_change=float(change.min()),better_rgb=int((changes[:,:,2]<0).sum()),
                max_rgb_increase=float(changes[:,:,2].max()))


def accept(stats):
    a,b=stats["before"],stats["after"]
    if stats["worse"] or a["mean"]>=b["mean"]:return "silhouette"
    if b["mae"]>a["mae"]:return "colour"
    return "accepted"


def label(row):
    return "assembly" if "chariot" in row[0] else "walk"


def check_clock(path,period,unit):
    tree,buf=read_glb(path)
    ref=np.arange(period+1)*unit.ms/1000.
    seq=times(tree,buf)
    if not seq or any(t.shape!=ref.shape or not np.allclose(t,ref,rtol=0.,atol=.000001)
                      for t in seq.values()):raise ValueError("Altered timing")


def check(row,unit,dest,solutions):
    name=row[0]
    n=int(row[3])//32
    rec=read(dest/"result.json")
    files=rec["files"]
    required={"walk.glb","walk.validation.json","scores.json","geometry.json","correction.npz"}
    if label(row)=="assembly":
        required.update({"assembly.glb","assembly.validation.json","assembly.json","split.motion.json",
                         "driver.glb","cart.glb","driver.validation.json","cart.validation.json"})
    if (rec["source"]!=row[-1] or rec["name"]!=name or rec["parent"]!=row[1] or
            not required.issubset(files) or any(sha(dest/f)!=h for f,h in files.items())):
        raise ValueError("Stale export "+str(dest))
    proof,=[path for path in (output_folder(d,name)/"fit.json" for d in solutions)
            if path.exists() and sha(path)==rec["fit"]]
    fit=read(proof)
    last=fit["checks"][-1]
    if (fit["source"]!=row[-1] or fit["correction"]!=files["correction.npz"]
            or fit["samples"]!=n*128 or fit["maximum"]>fit["cap"]+.0002
            or last["contacts"] or last["unsafe"] or last["area_min"]<.42999
            or last["edge_min"]<.69999 or last["edge_max"]>1.30001
            or last["support_px"]>.30 or last["acceleration_px"]>.65001):
        raise ValueError("Invalid fit evidence "+name)
    with np.load(dest/"correction.npz") as data:
        count=len(data["shape"])
        if fit.get("constant") and np.any(data["shape"]!=data["shape"][:1]):
            raise ValueError("Time varying correction on static object")
    for f in required:
        if f.endswith(".validation.json"):
            v=read(dest/f)["issues"]
            if v["numErrors"] or v["numWarnings"]:raise ValueError("glTF diagnostics")
    geo=read(dest/"geometry.json")
    if (geo["bones"]!=int(row[2]) or geo["substeps"]!=16 or len(geo["crossing_pairs"])!=16*n
            or any(geo["crossing_pairs"]) or geo["topology"]["rest_crossing_pairs"]
            or geo["loop_error_m"]>1.e-5 or geo["corrective"]["position_error_px"]>.008
            or rec["replay"]>.008):
        raise ValueError("Invalid motion "+name)
    if "imported_gpu_samples" in geo and (geo["imported_gpu_samples"]!=16*n or len(geo["blender_keys"])!=n
              or any(geo["blender_keys"]) or any(hit for t,hit in geo["blender_recheck"])):
        raise ValueError("Incomplete import check")
    for key in ("feature","carried"):
        if key in geo:
            part=geo[key]
            if (max(part["max_pairs"]) or part["rigid_error_px"]>.001
                    or max(part.get("cap_gap_px",0.),part.get("grip_worst_px",0.) or 0.)>1.):
                raise ValueError("Check detached object")
    if label(row)=="assembly":
        split=read(dest/"split.motion.json")
        assembly=read(dest/"assembly.json")
        if (split["checked"]!=n*2+1 or split["phases"]!=n or split["source_error_px"]>.008
                or split["separation_error_px"]>.008 or assembly["minimum"]<=40.
                or assembly["sole"]!=40 or assembly["max_error"]>=.008):
            raise ValueError("Check standing and detached versions")
    rigid=read(dest/"rigid.json") if (dest/"rigid.json").is_file() else {}
    if fit.get("rigid_check"):
        expected=sorted(set(fit["rigid_check"]["check"])|{int(t)*8 for t in fit["rigid_check"]["source"]})
        if rigid["blender"]!=[[i,0] for i in expected]:raise ValueError("Rigid contact recheck")
    if name=="trireme" and (fit["hull_check"]["minimum_px"]<=1.e-8 or "imported_gpu_samples" in geo):
        raise ValueError("Missing rigid proof")
    model=dest/(label(row)+".glb")
    check_clock(model,n,unit)
    values=np.asarray(read(dest/"scores.json")["values"])
    summary=evaluate(values)
    a=summary["before"]
    if values.shape[1]!=n or not np.allclose(
            [a["mean"]*100,a["lowest"]*100,a["above"],a["mae"]],
            [float(row[i]) for i in (4,5,6,7)],rtol=0.,atol=.000006):
        raise ValueError("Different baseline scores "+name)
    for k in ("before","after"):
        for field,v in rec["summary"][k].items():
            if abs(summary[k][field]-v)>1.e-8:raise ValueError("Stale summary")
    return dict(summary=summary,version=dest.parent.name,fit=proof.parent.parent.name,knots=count,
                frames=n*32,imported=n*16,samples=n*128,local=fit["local"],proof=rec["fit"],
                checked=sha(dest/"result.json"),digest=sha(model),original=row[-1],status=accept(summary),
                imported_keys=len(geo.get("blender_keys",geo["crossing_pairs"])),
                rechecks=len(geo.get("blender_recheck",[]))+len(rigid.get("blender",[])))


def scan(baseline,models,solutions,names):
    table,rows=entries(baseline)
    units=discover(ASSETS)
    data={}
    if set(names)-{r[0] for r in rows}:raise ValueError("Unknown names")
    for row in rows:
        name=row[0]
        if names and name not in names:continue
        parent=output_folder(row[1],name)/(label(row)+".glb")
        if sha(parent)!=row[-1]:raise ValueError("Baseline changed")
        candidates=[]
        for d in models:
            dest=output_folder(d,name)
            if not (dest/"result.json").exists():continue
            candidate=check(row,units[name],dest,solutions)
            candidates.append(candidate)
        eligible=[v for v in candidates if v["status"]=="accepted"]
        if not eligible:
            print("pending",name,[(v["version"],v["status"]) for v in candidates],flush=True)
            continue
        def quality(c):
            a=c["summary"]["after"]
            return a["mean"],a["lowest"],-a["mae"]
        winner=max(eligible,key=quality)
        data[name]=winner
        print("selected",name,winner["version"],round(quality(winner)[0]*100,4),flush=True)
    return table,rows,data


def aggregate(data):
    count=sum(v["frames"] for v in data.values())
    def numbers(key):
        stats=[v["summary"][key] for v in data.values()]
        weights=[v["frames"] for v in data.values()]
        return dict(models=float(np.mean([s["mean"] for s in stats])),
                    images=float(np.average([s["mean"] for s in stats],weights=weights)),
                    colour=float(np.average([s["mae"] for s in stats],weights=weights)),
                    at_target=sum(s["mean"]>=.99 for s in stats),every=sum(s["lowest"]>=.99 for s in stats),
                    above=sum(s["above"] for s in stats))
    return dict(before=numbers("before"),after=numbers("after"),count=len(data),frames=count,
                better=sum(s["summary"]["better"] for s in data.values()),
                better_rgb=sum(s["summary"]["better_rgb"] for s in data.values()),
                worse=sum(s["summary"]["worse"] for s in data.values()),
                samples=sum(s["samples"] for s in data.values()),imported=sum(s["imported"] for s in data.values()))


def publish(table,rows,data,output):
    if set(data)!={r[0] for r in rows}:raise ValueError("Incomplete collection")
    base=output_folder(output,"batch").parent
    archive=base.with_name(output+"_models.zip")
    path=base.with_name(output+"_status.csv")
    report=base.with_name(output+"_batch.json")
    if any(f.exists() for f in (archive,path,report)):raise FileExistsError(output)
    header=next(csv.reader(table.read_text("utf-8-sig").splitlines(),delimiter=";"))
    header[10:19]=["Сумма за цикл (16 отсчётов на фазу)","Позы из Blender","Пары при частой проверке",
                   "Опорные формы","Отсчёты на GPU (128 на фазу)","Повторная проверка в Blender",
                   "Положения с пересечениями","Метод проверки","Дополнительные отсчёты GPU"]
    tmp=archive.with_suffix(".build.zip")
    index=dict(source=sha(table),models=data,summary=aggregate(data))
    with ZipFile(tmp,"x",compression=ZIP_DEFLATED,compresslevel=2) as z:
        records=[]
        for row in sorted(rows):
            name=row[0]
            m=data[name]
            b=m["summary"]["after"]
            line=[name,m["version"],row[2],m["frames"],f'{100*b["mean"]:.7f}',f'{100*b["lowest"]:.7f}',
                  b["above"],f'{b["mae"]:.7f}',0,0,0,m["imported"],0,m["knots"],m["samples"],
                  m["rechecks"],0,"Blender BVH" if m["imported_keys"]==m["imported"] else "Blender + GPU",
                  m["local"],m["digest"]]
            records.append(line)
            p=output_folder(m["version"],name)/(label(row)+".glb")
            if sha(p)!=m["digest"]:raise ValueError("Model changed")
            z.write(p,"models/"+name+".glb")
        stream=io.StringIO()
        csv.writer(stream,delimiter=";").writerows([header,*records])
        summary=stream.getvalue().encode("utf-8-sig")
        z.writestr("review.csv",summary)
        z.writestr("audit.json",json.dumps(index,indent=2,ensure_ascii=False).encode("utf-8"))
    with ZipFile(tmp) as z:
        if (len(z.namelist())!=len(rows)+2 or z.read("review.csv")!=summary
                or json.loads(z.read("audit.json"))!=index):raise ValueError("Incomplete archive")
        for name,m in data.items():
            if sha256(z.read("models/"+name+".glb")).hexdigest()!=m["digest"]:
                raise ValueError("Changed model in archive")
    tmp.rename(archive)
    path.write_bytes(summary)
    index.update(archive=sha(archive),table=sha(path))
    save(report,index)
    print(archive,index["archive"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("baseline")
    parser.add_argument("--models",nargs="+",required=True)
    parser.add_argument("--solutions",nargs="+",required=True)
    parser.add_argument("--names",nargs="+",default=[])
    parser.add_argument("--publish")
    args=parser.parse_args()
    throttle(2)
    result=scan(args.baseline,args.models,args.solutions,args.names)
    if result[2]:print(aggregate(result[2]),flush=True)
    if args.publish:publish(*result,args.publish)