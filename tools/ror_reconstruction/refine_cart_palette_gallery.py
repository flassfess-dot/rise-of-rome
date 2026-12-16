"""Publish the self-contained review and validate the colour sheets with every new GLB."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import zipfile
from hashlib import sha256

import numpy as np

from night_worker import sha,throttle
from refine_cart_gallery import UNITS
from refine_cart_publish import stage,signature
from refine_source import output_folder
from rig_gltf import read_glb


def package(edition):
    folder=output_folder(edition,"chariot").parent
    movie=json.loads((folder/"materials.json").read_bytes())
    views=list(range(32))
    if (movie["views"]!=views or movie["frames"]!=2880 or movie["period"]!=45
            or set(movie["files"])!={"materials.mp4",*(f"D{d:02}.png" for d in views)}
            or any(sha(folder/f)!=h for f,h in movie["files"].items())):
        raise ValueError("Check full video")
    args=["ffprobe","-v","error","-select_streams","v:0","-skip_frame","nokey",
          "-show_entries","frame=pts_time:stream=duration,nb_frames,width,height","-of","json",str(folder/"materials.mp4")]
    check=json.loads(subprocess.check_output(args))
    fields=check["streams"][0]
    times=[float(row["pts_time"]) for row in check["frames"]]
    if (fields["width"]!=1920 or fields["height"]!=1080 or int(fields["nb_frames"])!=2880
            or float(fields["duration"])!=96. or not np.allclose(times,np.arange(0.,96.,3.))):
        raise ValueError("Check video timing")
    paths=[folder/f for f in movie["files"]]+[folder/"materials.json"]
    dataset=[]
    for name,title in UNITS.items():
        src=folder/name
        info=json.loads((src/"colour.json").read_bytes())
        baseline,rig,proof=stage(info["previous"],name)
        if (info["name"]!=name or info["source"]!=proof["parts"]["output"]
                or info["geometry"]!=proof["parts"]["source"] or info["rig"]!=proof["source"]
                or set(info["files"])!={"assembly.glb","validation.json","colour.csv"}
                or any(sha(src/f)!=h for f,h in info["files"].items())
                or movie["sources"][name][1]!=info["files"]["assembly.glb"]):
            raise ValueError("Check source assembly")
        if signature(*read_glb(src/"assembly.glb"))!=signature(*read_glb(baseline/"assembly.glb")):
            raise ValueError("Changed rig or non-colour data")
        rows=list(csv.reader((src/"colour.csv").read_text("utf-8-sig").splitlines(),delimiter=";"))[1:]
        if [(r[0],int(r[1])) for r in rows]!=[(f"D{d:02}",p+1) for d in views for p in range(45)]:
            raise ValueError("Wrong pose order")
        values=np.asarray([r[2:] for r in rows],float).reshape(32,45,3)
        reference=np.asarray(json.loads((rig/"scores.json").read_bytes())["values"])[:,:,1]
        scores=info["scores"]
        if (not np.allclose(values[:,:,0]/100.,reference[:,:,0]) or not np.array_equal(values[:,:,1],reference[:,:,2])
                or not np.allclose(values[:,:,1:].mean((0,1)),[scores["before"],scores["after"]])
                or not (values[:,:,2].mean(1)<values[:,:,1].mean(1)).all()
                or np.sum(values[:,:,2]<values[:,:,1])!=scores["improved"]):
            raise ValueError("Check colour scores")
        if movie.get("compare"):
            from refine_cart_palette_review import previous
            _,before,source,_=previous(movie["compare"],name)
            if source!=movie["sources"][name][0]:
                raise ValueError("Incorrect comparison edition")
            values[:,:,1]=before[:,:,2]
            comparison=src/"comparison.csv"
            with comparison.open("w",encoding="utf-8-sig",newline="") as stream:
                writer=csv.writer(stream,delimiter=";")
                writer.writerow(["Ракурс","Фаза","Силуэт до, %","Силуэт после, %","Ошибка RGB до","Ошибка RGB после"])
                for d in views:
                    for p in range(45):
                        writer.writerow([f"D{d:02}",p+1,float(before[d,p,0])*100,*values[d,p]])
            paths.append(comparison)
        elif movie["sources"][name][0]!=info["source"]:
            raise ValueError("Incorrect initial assembly")
        dataset.append(dict(name=name,title=title,scores=np.round(values[:,:,1:],6).tolist()))
        paths.extend([src/"colour.json",*(src/file for file in info["files"])])
        print(name,int(np.sum(values[:,:,2]<values[:,:,1])),"of 1440","MAE",values[:,:,1:].mean((0,1)),flush=True)
    layout=Path(__file__).with_name("cart_palette.html").read_text(encoding="utf-8")
    if movie.get("compare"):layout=layout.replace("colour.csv","comparison.csv")
    if (folder/"overview.json").is_file():
        preview=json.loads((folder/"overview.json").read_bytes())
        if (set(preview["files"])!={"overview.mp4","overview.png"} or preview["period"]!=45
                or len(preview["views"])!=8 or set(preview["sources"])!=set(UNITS)
                or any(sha(folder/f)!=h for f,h in preview["files"].items())
                or any(preview["sources"][name][1]!=movie["sources"][name][1] for name in UNITS)):
            raise ValueError("Check full-unit overview")
        layout=layout.replace('<nav><a href="materials.mp4">','<nav><a href="overview.mp4">Модели целиком</a><a href="materials.mp4">')
        paths.extend([folder/"overview.json",folder/"overview.mp4",folder/"overview.png"])
    archer=folder/"chariot_archer"
    if (archer/"joinery.json").is_file():
        detail=json.loads((archer/"joinery.json").read_bytes())
        if (detail["inputs"]!=movie["sources"]["chariot_archer"]
                or set(detail["files"])!={"joinery.mp4","joinery.csv",*(f"sample{d:02}.png" for d in views)}
                or any(sha(archer/p)!=h for p,h in detail["files"].items())):
            raise ValueError("Check close-up comparison")
        paths.append(archer/"joinery.json")
        paths.extend(archer/p for p in detail["files"])
        layout=layout.replace('<a href="materials.mp4">',
            '<a href="chariot_archer/joinery.mp4">Лучник крупно</a><a href="materials.mp4">')
    if (folder/"deck.json").is_file():
        from refine_platform_review import VIEWS,PHASE
        record=json.loads((folder/"deck.json").read_bytes())
        if (record["sources"]!=movie["sources"] or record["views"]!=list(VIEWS)
                or record["phase"]!=PHASE or set(record["files"])!={f"deck{d:02}.png" for d in VIEWS}
                or any(sha(folder/f)!=h for f,h in record["files"].items())):
            raise ValueError("Check platform comparison")
        paths.append(folder/"deck.json")
        paths.extend(folder/p for p in record["files"])
        links=" ".join(f'<a href="deck{d:02}.png">D{d:02}</a>' for d in VIEWS)
        layout=layout.replace("<footer>",f"<p>Настил крупно и отдельно от кузова · {links}</p>\n<footer>")
    if (folder/"drivers.json").is_file():
        from refine_driver_review import VIEWS,PHASE
        record=json.loads((folder/"drivers.json").read_bytes())
        if (record["sources"]!=movie["sources"] or record["views"]!=list(VIEWS)
                or record["phase"]!=PHASE or set(record["files"])!={f"drivers{d:02}.png" for d in VIEWS}
                or any(sha(folder/f)!=h for f,h in record["files"].items())
                or any(record["drivers"][name]!=[sha(output_folder(movie["compare"],name)/"driver.glb"),
                                                 sha(folder/name/"driver.glb")] for name in UNITS)):
            raise ValueError("Check driver comparison")
        paths.append(folder/"drivers.json")
        paths.extend(folder/p for p in record["files"])
        links=" ".join(f'<a href="drivers{d:02}.png">D{d:02}</a>' for d in VIEWS)
        layout=layout.replace("<footer>",f"<p>Возницы до и после · {links}</p>\n<footer>")
    if any((folder/name/"verified.json").is_file() for name in UNITS):
        from refine_cart_inspect import page as parts_page
        paths.extend(parts_page(folder,movie))
        layout=layout.replace("<nav><a ",'<nav><a href="parts.html">Показать по частям</a><a ',1)
    if (folder/"separate.json").is_file():
        if folder/"separate.mp4" not in paths:raise ValueError("Check detached files")
        layout=layout.replace("<footer>",'<p><a href="separate.mp4">Возница и пустая колесница в движении</a>'
                              '<a href="separate24.png">Вид сзади</a><a href="separate00.png">Вид сбоку</a></p>\n<footer>')
    if folder/"lining.png" in paths:
        layout=layout.replace("<footer>",'<p><a href="lining.png">Сравнить окраску изнутри и снаружи</a></p>\n<footer>')
    page=layout.replace("%%SCORES%%",json.dumps(dataset,ensure_ascii=False,separators=(",",":")))
    index=folder/"index.html"
    index.write_text(page,encoding="utf-8")
    paths.append(index)
    archive=folder.parent/("chariots_"+edition+".zip")
    pending=archive.with_suffix(".build.zip")
    if len(set(paths))!=len(paths) or archive.exists():raise FileExistsError(archive)
    with zipfile.ZipFile(pending,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in paths:
            mode=zipfile.ZIP_STORED if p.suffix in [".mp4",".png"] else zipfile.ZIP_DEFLATED
            z.write(p,p.relative_to(folder).as_posix(),compress_type=mode)
    with zipfile.ZipFile(pending) as z:
        if len(z.namelist())!=len(paths) or z.testzip() is not None:raise ValueError("Invalid archive")
        for p in paths:
            if sha256(z.read(p.relative_to(folder).as_posix())).hexdigest()!=sha(p):raise ValueError("Check "+p.name)
    pending.replace(archive)
    print(archive,len(paths),archive.stat().st_size,sha(archive),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("edition")
    args=parser.parse_args()
    throttle(1)
    package(args.edition)