"""Show the actual cavalry reference next to the separated horses and the final assembly."""
import argparse
import subprocess
import numpy as np
from PIL import Image

from night_worker import save,sha,throttle
from refine_actor_movie import encoder,poster,probe
from refine_actor_stage import Stage
from refine_actor_verify import decode
from refine_action_bundle import checked
from refine_silhouette_review import encoder_environment
from refine_source import ASSETS,PixelCentre,discover,output_folder


def rider_phase(t):
    return ((2*t+1)//3)%30


def reference(donor,seq,d,t):
    # Project the exact registration used in refine_haunch.resample. The
    # original pixel colours are kept. Do not mix the two neighbouring poses.
    offset=np.array(seq.orbit.anchor)-donor.orbit.anchor+(seq.orbit.basis(d,30)@np.array([0.,-86.,0.]))[:2]
    frame=donor.frame(d,rider_phase(t))
    ref=Image.new("RGBA",(seq.orbit.canvas_size,)*2)
    ref.paste(frame,tuple(np.rint(offset).astype(int)))
    return ref


def provenance(model,new,previous):
    visited=set()
    while model not in visited:
        visited.add(model)
        rig=output_folder(new["rig"],model.name)
        parent=checked(rig,"result.json")
        if new["source"]!=sha(rig/"result.json"):raise ValueError("Check rig provenance")
        prior=output_folder(new["previous"],model.name)
        if parent.get("donor"):
            if prior!=previous:raise ValueError("Check the pre-transfer comparison")
            return parent
        if new.get("original")!=sha(prior/"actors.json"):raise ValueError("Missing import")
        new=checked(prior,"actors.json")
        model=prior
    raise ValueError("Circular model history")


def movie(previous,model,dest):
    old=checked(previous,"actors.json")
    new=checked(model,"actors.json")
    before=Stage(output_folder(old["rig"],model.name),previous)
    after=Stage(output_folder(new["rig"],model.name),model)
    parent=provenance(model,new,previous)
    donor=PixelCentre(discover(ASSETS)["heavy_cavalry"])
    seq=after.seq
    if (parent.get("donor") is None or parent["reference"]!=sha(output_folder(parent["donor"],"heavy_cavalry")/"result.json")
            or donor.period!=30 or seq.period!=45):
        raise ValueError("Check donor and cycle")
    dest.mkdir(exist_ok=False,parents=True)
    file=dest/"models.mp4"
    book=[]
    with subprocess.Popen(encoder(file),stdin=subprocess.PIPE,env=encoder_environment()) as stream:
        for kind in ("donor","stride"):
            for d in ((24,20,16,0,28,23,25) if kind=="donor" else (24,23,25,20,16,0,28,8)):
                a,b=before.projected(d),after.projected(d)
                c=np.array(seq.orbit.anchor)+(seq.orbit.basis(d,30)@np.array([0.,-37.,69.]))[:2]
                x,y=np.rint(c-[78.,96.]).astype(int)
                close=(x,y,x+156,y+192)
                if kind=="donor":
                    refs=[reference(donor,seq,d,t) for t in range(45)]
                else:refs=[seq.frame(d,t) for t in range(45)]
                r=np.array([frame.getbbox() for frame in refs])
                lo=np.minimum(np.minimum(a[:,:,:2].min((0,1)),b[:,:,:2].min((0,1))),r[:,:2].min(0))
                hi=np.maximum(np.maximum(a[:,:,:2].max((0,1)),b[:,:,:2].max((0,1))),r[:,2:].max(0))
                lo=np.minimum(lo,close[:2])
                hi=np.maximum(hi,close[2:])
                wide=tuple(np.r_[np.floor(lo-8),np.ceil(hi+9)].astype(int))
                key=f"{kind}_{d:02}.png"
                book.append(dict(view=d,start=len(book)*3,kind=kind,poster=key,phase=9))
                for t,ref in enumerate(refs):
                    hero=after.draw(b[t],1)
                    scene=after.draw(b[t])
                    shots=[ref,before.draw(a[t],1),hero,scene] if kind=="donor" else [ref,before.draw(a[t]),scene,hero]
                    page=poster([Image.fromarray(np.asarray(pic)) for pic in shots],d,t,kind,wide,close)
                    if t==8:page.save(dest/key)
                    stream.stdin.write(page.tobytes())
        stream.stdin.close()
        if stream.wait():raise ValueError("Video encoding")
    meta=probe(file,len(book))
    errors=decode(dest,dict(chapters=book))
    save(dest/"video.json",dict(files={p.name:sha(p) for p in dest.iterdir()},chapters=book,stream=meta,
         donor=sha(donor.unit.sheet),reference=sha(previous/"actors.json"),model=sha(model/"actors.json"),decoded=errors))
    print(meta,max(errors),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("paths",nargs=3)
    args=parser.parse_args()
    throttle(2)
    movie(*(output_folder(path,"chariot_archer") for path in args.paths))