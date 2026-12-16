"""Compare both standalone assemblies against the same 1,440 frames after reimport."""
import argparse
import numpy as np
from night_worker import save,sha,throttle
from refine_actor_stage import Stage,through
from refine_actor_verify import compare
from refine_action_bundle import checked
from refine_export import metrics
from refine_silhouette_publish import evaluate
from refine_source import output_folder


def audit(src,model,samples,dest):
    rec=checked(model,"actors.json")
    prior=output_folder(rec["parent"],src.name)
    old=output_folder(rec["previous"],src.name)
    stage=Stage(src,model)
    before=Stage(prior,old)
    refs=np.load(samples/"walk_4.npy",mmap_mode="r")[24,:,:,:,3]>127
    proof=through(stage,prior)
    sides=[compare(s,refs) for s in (before,stage)]
    for label,side in zip(("before","after"),sides):
        print(label,proof[label],side["same"],side["corr"],flush=True)
    data=np.zeros((32,45,2,3))
    for d in range(32):
        for i,s in enumerate((before,stage)):
            for t,q in enumerate(s.projected(d)):
                data[d,t,i]=metrics(stage.seq.frame(d,t),s.draw(q))
        if d%8==7:print("audited",d+1,flush=True)
    stats=evaluate(data)
    print(stats,flush=True)
    dest.mkdir(exist_ok=False,parents=True)
    save(dest/"scores.json",dict(values=data.tolist()))
    save(dest/"visibility.json",dict(rays=proof,sides=sides))
    save(dest/"audit.json",dict(source=sha(model/"actors.json"),previous=sha(old/"actors.json"),summary=stats,
         rear=dict(before=proof["before"],after=proof["after"]),files={p.name:sha(p) for p in dest.iterdir()}))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("src","model","samples","dest"):parser.add_argument(arg)
    args=parser.parse_args()
    throttle(2)
    audit(*(output_folder(path,"chariot_archer") for path in (args.src,args.model,args.samples,args.dest)))