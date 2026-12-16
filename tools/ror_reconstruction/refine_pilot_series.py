"""Run or resume a single-skin correction series for the three early walk rigs."""
import argparse
import numpy as np

from night_worker import save,sha
from refine_action_bundle import checked
from refine_cart_views import light
from refine_contours import Silhouettes,gpu
from refine_pilot_fit import relax
from refine_pilot_guard import guard
from refine_pilot_keys import keyfit
from refine_pilot_mesh import load,pilotpath,PILOTS
from refine_pilot_polish import polish,improve
from refine_pilot_robe import staff_shape
from refine_source import output_folder


STAGES={
    "villager_default":("coarse","contour","fine","keys","strict"),
    "lion":("coarse","contour","fine"),
    "priest":("coarse","staff","fabric"),
}


def refine(name,stage,model,m,s,tri,uv,prior):
    human=name=="villager_default"
    if stage=="staff":
        staff,goal=staff_shape(s,m,prior)
        shape=prior.copy()
        shape[:,staff]=goal
        budget=np.full((*shape.shape[:2],1),.85,np.float32)
        budget[:,staff]=0.
        return shape,budget,shape.copy()
    if stage=="fabric":
        shape,budget=improve(model,m,s,tri,uv,prior,500)
    elif stage=="contour":
        shape,budget=polish(model,m,s,prior,400,1.1 if human else 2.4)
    elif stage=="fine":
        shape,budget=polish(model,m,s,prior,300 if human else 420,.55 if human else 2.8,focus=human)
    elif stage in ("keys","strict"):
        strict=stage=="strict"
        shape,budget=keyfit(model,m,s,prior,steps=380 if strict else 400,strict=strict)
    else:
        raise ValueError(stage)
    return shape,budget,prior


def resume(src,expected):
    record=checked(src,"stage.json")
    if any(record.get(k)!=v for k,v in expected.items()):
        raise ValueError("Check rig, source sheet, recipe and previous phase")
    with np.load(src/"fit.npz") as fit:
        return fit["q"]


def run(name,tag):
    seq,m,s,_,tri,uv,_=load(name)
    angle=PILOTS[name][2]
    base=dict(name=name,sheet=sha(seq.unit.sheet),rig=sha(pilotpath(name)),angle=angle)
    key=None
    model=None
    prior=None
    for stage in STAGES[name]:
        out=output_folder(tag+"_"+stage,name)
        expected=dict(**base,stage=stage,parent=key)
        if (out/"stage.json").exists():
            prior=resume(out,expected)
            key=sha(out/"stage.json")
            print("reuse",name,stage,flush=True)
            continue
        print(name,stage,flush=True)
        if stage=="coarse":
            q,budget,model=relax(seq,m,s,angle)
            ref=None
        else:
            if model is None:model=Silhouettes(seq,angle,m)
            q,budget,ref=refine(name,stage,model,m,s,tri,uv,prior)
        local=stage=="coarse" and name!="villager_default"
        q,xyz,history=guard(model,m,s,q,budget,reference_shape=ref,local=local)
        _,score=model.forces(gpu(xyz),fine=4.,per_view=True)
        out.mkdir(parents=True,exist_ok=False)
        np.savez(out/"fit.npz",q=q,points=xyz,score=score.cpu().numpy())
        save(out/"passes.json",history)
        files={f.name:sha(f) for f in out.iterdir() if f.is_file()}
        save(out/"stage.json",dict(**expected,files=files))
        key=sha(out/"stage.json")
        prior=q
        print(name,stage,float(score.mean()),float(score.min()),int((score>=.99).sum()),flush=True)
    return out


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tag")
    cli.add_argument("names",nargs="+",choices=PILOTS)
    cli.add_argument("--publish",action="store_true",help="Re-import, validate, and check deformation")
    args=cli.parse_args()
    light()
    for name in args.names:
        fitted=run(name,args.tag)
        if args.publish:
            from refine_pilot_export import publish
            from refine_pilot_quality import audit
            publish(name,fitted,output_folder(args.tag,name))
            audit(name,args.tag,output_folder(args.tag+"_quality",name))