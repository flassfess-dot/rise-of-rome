"""Publish an offline player and lossless error counts for a versioned GLB collection."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image

from night_worker import save,sha,throttle
from refine_asset_diagnose import entries
from refine_source import ROOT,output_folder

NAMES={
    "armored_elephant": "Бронированный слон",
    "artifact": "Артефакт",
    "axeman": "Топорщик",
    "ballista": "Баллиста",
    "bowman": "Лучник",
    "broadsword": "Мечник с широким мечом",
    "camel_rider": "Всадник на верблюде",
    "catapult": "Катапульта",
    "cavalry": "Кавалерия",
    "chariot": "Обычная колесница",
    "chariot_archer": "Колесница с лучником",
    "clubman": "Воин с дубиной",
    "composite_bowman": "Лучник с составным луком",
    "crocodile": "Крокодил",
    "elephant": "Слон",
    "elephant_archer": "Лучник на слоне",
    "gazelle": "Газель",
    "heavy_cavalry": "Тяжёлая кавалерия",
    "hoplite": "Гоплит",
    "horse_archer": "Конный лучник",
    "improved_bowman": "Улучшенный лучник",
    "longsword": "Мечник с длинным мечом",
    "phalanx": "Фаланга",
    "scout": "Разведчик",
    "scythed_chariot": "Серпоносная колесница",
    "shortsword": "Мечник с коротким мечом",
    "slinger": "Пращник",
    "stone_thrower": "Камнемёт",
    "trireme": "Триера",
    "villager_farmer": "Земледелец",
    "villager_farmer_carry": "Земледелец с урожаем",
    "villager_fisher_carry": "Рыбак с уловом",
    "villager_forager": "Собиратель",
    "villager_forager_carry": "Собиратель с грузом",
    "villager_hunter": "Охотник",
    "villager_hunter_carry": "Охотник с добычей",
    "villager_lumber": "Лесоруб",
    "villager_lumber_carry": "Лесоруб с древесиной",
    "villager_miner": "Рудокоп",
    "villager_miner_carry_gold": "Рудокоп с золотом",
    "villager_miner_carry_stone": "Рудокоп с камнем",
    "war_elephant": "Боевой слон"
}


def validate(data,row):
    n=int(row[3])//32
    if (data["name"]!=row[0] or data["model"]!=row[-1] or data["period"]!=n
            or data["dilation"]!=2 or len(data["views"])!=32
            or data["file"] not in [f"{row[1]}/{row[0]}/{piece}.glb" for piece in ("walk","assembly")]
            or data["fields"]!=["common","lost","added","blocked3","blocked6","rgb_mae"]):
        raise ValueError("Check snapshot or metrics schema")
    a=np.asarray([v["frames"] for v in data["views"]],float)
    if a.shape!=(32,n,6) or not np.isfinite(a).all() or a.min()<0 or np.any(a[:,:,:5]%1) or a[:,:,5].max()>255:
        raise ValueError("Invalid counts")
    common,lost,added,three,six,rgb=a.transpose(2,0,1)
    if (np.any(six>three) or np.any(three>lost) or np.any(common==0)):
        raise ValueError("Conflict counts outside missing pixels")
    iou=common/(common+lost+added)
    if (not np.allclose([iou.mean()*100,iou.min()*100,rgb.mean()],[float(row[j]) for j in (4,5,7)],rtol=0.,atol=.000006)
            or int((iou>=.99).sum())!=int(row[6])):
        raise ValueError("Mismatched batch metrics")
    return iou,a


def record(directory,entry,digest):
    dest=directory/entry[0]
    report=dest/"audit.json"
    data=json.loads(report.read_bytes())
    iou,a=validate(data,entry)
    if data["table"]!=digest or sha(ROOT/"experiments"/data["file"])!=entry[-1]:
        raise ValueError("Model or table changed")
    size=[]
    for d,view in enumerate(data["views"]):
        path=dest/f"D{d:02}.webp"
        if sha(path)!=view["sha256"]:raise ValueError(f"{path.name} changed")
        w,h,c=view["width"],view["height"],view["columns"]
        with Image.open(path) as im:
            if min(w,h,c)<1 or im.size!=(w*3*c,h*((data["period"]+c-1)//c)):
                raise ValueError("Check atlas dimensions")
        size.append([w,h,c])
    d,p=map(int,np.unravel_index(iou.argmin(),iou.shape))
    values=np.concatenate((a[:,:,:5].astype(int).reshape(-1,5),np.rint(a[:,:,5:]*100000).astype(int).reshape(-1,1)),axis=1)
    summary=dict(name=entry[0],title=NAMES.get(entry[0],entry[0]),model=data["file"],period=data["period"],size=size,
                 mean=float(iou.mean()),rgb=float(a[:,:,5].mean()),minimum=float(iou.min()),worst=[d,p],
                 above=int((iou>=.99).sum()),count=int(iou.size),totals=a[:,:,:5].sum((0,1)).astype(int).tolist(),
                 audit=sha(report))
    return dict(**summary,values=values.tolist()),summary,iou,a


def reuse_directory(edition):
    """Check the parent edition once. Reuse its WebP pages only for byte-identical models."""
    folder=output_folder(edition,"index").parent
    old=json.loads((folder/"index.json").read_bytes())
    src,rows=entries(old["label"])
    if old["source"]!=sha(src) or any(sha(folder/f)!=h for f,h in old["files"].items()):
        raise ValueError("Earlier index changed")
    by_name={q["name"]:q for q in old["units"]}
    if len(by_name)!=len(rows):raise ValueError("Earlier batch incomplete")
    return folder,old["source"],by_name


def resolve(directory,row,digest,cache=None):
    if (directory/row[0]/"audit.json").is_file() or cache is None:
        return record(directory,row,digest)
    folder,prior,units=cache
    name=row[0]
    meta=units[name]
    if "pages" in meta:
        folder=output_folder(meta["pages"],name).parent
        prior=meta["manifest"]
    report=folder/name/"audit.json"
    if sha(report)!=meta["audit"]:raise ValueError("Earlier audit changed")
    result=record(folder,row,prior)
    for data in result[:2]:data.update(pages=folder.name,manifest=prior)
    return result


def build(label,out,subset,reuse=None):
    src,rows=entries(label)
    digest=sha(src)
    directory=output_folder(out,"index").parent
    cache=reuse_directory(reuse) if reuse else None
    if subset:
        if set(subset)-set(row[0] for row in rows):raise ValueError("Unknown unit")
        rows=[row for row in rows if row[0] in subset]
    stem="preview" if subset else "index"
    page=directory/(stem+".html")
    table=directory/(stem+".csv")
    temp=table.with_suffix(".build.csv")
    full=[]
    brief=[]
    with temp.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.writer(stream,delimiter=";")
        writer.writerow(["Модель","Имя","Ракурс","Фаза","Силуэт, %","Ошибка RGB","Общие пиксели","Недостаёт",
                         "Лишние","Недостаёт и противоречат 3+ видам","Недостаёт и противоречат 6+ видам"])
        for row in rows:
            entry,stat,iou,a=resolve(directory,row,digest,cache)
            full.append(entry)
            brief.append(stat)
            for d,p in np.ndindex(iou.shape):
                writer.writerow([entry["title"],row[0],f"D{d:02}",p+1,float(iou[d,p]*100),a[d,p,5],*a[d,p,:5].astype(int)])
            print(row[0],stat["worst"],stat["totals"],flush=True)
    layout=Path(__file__).with_name("asset_diagnose.html").read_text("utf-8")
    if layout.count("%%ITEMS%%")!=1:raise ValueError("Incorrect template")
    body=layout.replace("%%CSV%%",table.name).replace("%%ITEMS%%",json.dumps(full,ensure_ascii=False,separators=(",",":")))
    pending=page.with_suffix(".build.html")
    pending.write_text(body,encoding="utf-8")
    temp.replace(table)
    pending.replace(page)
    stats=dict(label=label,source=digest,models=len(brief),frames=sum(x["count"] for x in brief),
               average=float(np.mean([x["mean"] for x in brief])),above=sum(x["mean"]>=.99 for x in brief),
               totals=np.sum([x["totals"] for x in brief],axis=0).tolist())
    print(page,stats,flush=True)
    save(page.with_suffix(".json"),dict(**stats,units=brief,files={f.name:sha(f) for f in (table,page)}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("out")
    parser.add_argument("--preview",nargs="+")
    parser.add_argument("--reuse",help="Reference the verified, unchanged units of an earlier gallery")
    args=parser.parse_args()
    throttle(1)
    build(args.label,args.out,args.preview,args.reuse)