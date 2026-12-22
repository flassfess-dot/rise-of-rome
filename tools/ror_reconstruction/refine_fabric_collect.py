"""Resume the final texture export, sharing only previously verified, identical choices."""
import argparse
import shutil

from night_hull import native
from night_worker import save,sha,throttle
from refine_action_bundle import checked
from refine_fabric import entries,inventory
from refine_fabric_publish import publish
from refine_fabric_review import run
from refine_source import ROOT,discover,ASSETS,output_folder


def prior(folder,file):
    return checked(folder,file) if (folder/file).is_file() else None


def collect(rows,choices,out,selected,cache=None):
    for n in selected:
        src=output_folder(choices,n)
        decision=prior(src,"detail.json")
        if not decision:continue
        folder=output_folder(out,n)
        result=prior(folder,"model.json")
        if result:
            if result["detail"]!=sha(src/"detail.json"):raise ValueError("Check prior export")
            continue
        if cache:
            old=output_folder(cache,n)
            record=prior(old,"model.json")
            if (record and record["source"]==decision["source"]==rows[n]["source"]
                and record["detail"]==decision["initial"] and decision["first"]==decision["selection"]):
                folder.mkdir(parents=True,exist_ok=False)
                for leaf in old.iterdir():
                    if leaf.name!="model.json" and leaf.is_file():shutil.copyfile(leaf,folder/leaf.name)
                save(folder/"model.json",dict(record,detail=sha(src/"detail.json")))
                checked(folder,"model.json")
                print("matched",n,flush=True)
                continue
        publish(n,rows[n],src,folder)


def review(out,screen,selected,cache=None):
    rows=inventory()
    db=discover(ASSETS)
    lib=native(ROOT)
    for n in selected:
        folder=output_folder(out,n)
        dest=output_folder(screen,n)
        rec=prior(folder,"model.json")
        if not rec:continue
        existing=prior(dest,"review.json")
        if existing:
            if existing["model"]!=sha(folder/"model.json"):raise ValueError("Check prior review")
            continue
        if cache:
            old=output_folder(cache,n)
            record=prior(old,"review.json")
            if record:
                model=output_folder(record["source"],n)
                if (record["model"]==sha(model/"model.json")
                        and checked(model,"model.json")["files"]==rec["files"]):
                    dest.mkdir(exist_ok=False,parents=True)
                    for leaf in record["files"]:shutil.copyfile(old/leaf,dest/leaf)
                    save(dest/"review.json",dict(record,source=out,model=sha(folder/"model.json")))
                    checked(dest,"review.json")
                    print("matched",n,flush=True)
                    continue
        run(n,rows,db,folder,dest,lib)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("baskets")
    cli.add_argument("choices")
    cli.add_argument("out")
    cli.add_argument("--cache")
    cli.add_argument("--screen")
    cli.add_argument("--only",nargs="+")
    cli.add_argument("--reverse",action="store_true")
    args=cli.parse_args()
    throttle(2)
    rows=entries(args.baskets)
    selected=args.only or sorted(rows,reverse=args.reverse)
    if args.screen:review(args.out,args.screen,selected,args.cache)
    else:collect(rows,args.choices,args.out,selected,args.cache)