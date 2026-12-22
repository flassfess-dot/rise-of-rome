"""Measure the earlier versions used as the left 3D panel for four custom texture fixes."""
import argparse

from night_worker import save,sha
from refine_action_bundle import checked
from refine_carried import SUPPORTED
from refine_cart_views import light
from refine_fabric import inventory,load
from refine_source import discover,ASSETS,output_folder
from refine_texture_detail import quality,observe


def measure(n,record,db,dest):
    rec=record.copy()
    if n=="priest":
        prior=output_folder("pilots_v1483",n)
        checked(prior,"result.json")
        rec.update(version=prior.parent.name,source=sha(prior/"walk.glb"))
    glb,seq,angle,data=load(n,rec,db)
    rays,links=observe(seq,angle,data)
    result=quality(data[3],rays,links)
    dest.mkdir(exist_ok=False,parents=True)
    save(dest/"prior.json",dict(version=rec["version"],source=sha(glb),sheet=sha(seq.unit.sheet),values=result))
    print(n,result,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dest")
    args=cli.parse_args()
    light()
    rows=inventory()
    db=discover(ASSETS)
    for n in ("priest",*SUPPORTED):
        measure(n,rows[n],db,output_folder(args.dest,n))