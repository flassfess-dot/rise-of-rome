"""Show the moving carriage under the same projection, at equal scale, with and without the team."""
import argparse
import subprocess

import numpy as np
from PIL import Image

from night_worker import save,sha,throttle
from refine_actor_movie import encoder,probe,poster
from refine_actor_verify import decode
from refine_action_bundle import checked
from refine_fit import Skin
from refine_rim_audit import inputs
from refine_rolling import controls
from refine_silhouette_review import encoder_environment
from refine_source import output_folder


TITLES={"chariot_archer":"Колесница с лучником","chariot":"Колесница","scythed_chariot":"Парная упряжка"}
ANGLES=(0,16,2,18,24,25,8,7,20,28)


def crops(seq,centres,view,a,b):
    # The nearest axle is chosen once. The inset never follows a moving silhouette.
    c=centres@seq.orbit.basis(view,30).T
    centre=c[c[:,2].argmax(),:2]+seq.orbit.anchor
    x,y=np.rint(centre-[56,69]).astype(int)
    lo=np.floor(np.minimum(a[:,:,:2].min((0,1)),b[:,:,:2].min((0,1)))-12).astype(int)
    hi=np.ceil(np.maximum(a[:,:,:2].max((0,1)),b[:,:,:2].max((0,1)))+13).astype(int)
    return tuple(np.r_[lo,hi]),(x,y,x+112,y+138)


def movie(model,dest,wood=False):
    rec=checked(model,"actors.json")
    before,stage=inputs(model)
    sk=Skin.load(output_folder(rec["rig"],model.name)/"skin.npz")
    centres=sk.joints[controls(sk)]
    dest.mkdir(exist_ok=False,parents=True)
    file=dest/"models.mp4"
    book=[]
    with subprocess.Popen(encoder(file),stdin=subprocess.PIPE,env=encoder_environment()) as stream:
        for d in ((8,7,9,0,16,24,25,20,28,2) if wood else ANGLES):
            a,b=before.projected(d),stage.projected(d)
            wide,close=crops(stage.seq,centres,d,a,b)
            kind="wood" if wood else "wheel"
            if wood:
                # The coupling is best seen in profile. D24 looks through the front rail.
                target=[0.,-33.,84.] if d in (0,16,2) else [0.,43.,106.]
                x,y=np.rint(stage.seq.orbit.anchor+(stage.seq.orbit.basis(d,30)@target)[:2]-[72,89]).astype(int)
                close=(x,y,x+144,y+178)
            key=f"{kind}_{d:02}.png"
            book.append(dict(view=d,start=len(book)*3,kind=kind,poster=key,phase=9))
            for t in range(45):
                shots=[stage.seq.frame(d,t),before.draw(a[t]),stage.draw(b[t]),stage.draw(b[t],2)]
                images=[Image.fromarray(np.asarray(pic)) for pic in shots]
                page=poster(images,d,t,"wheel",wide,close,TITLES[model.name]+("   /   Рама и кузов" if wood else "   /   Обод и спицы"))
                if t==8:page.save(dest/key)
                stream.stdin.write(page.tobytes())
        stream.stdin.close()
        if stream.wait():raise ValueError("Movie failed")
    meta=probe(file,len(book))
    errors=decode(dest,dict(chapters=book))
    save(dest/"video.json",dict(files={p.name:sha(p) for p in dest.iterdir()},chapters=book,stream=meta,
         reference=rec["original"],model=sha(model/"actors.json"),decoded=errors))
    print(model.name,meta,max(errors),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("dest")
    parser.add_argument("names",nargs="+")
    parser.add_argument("--wood",action="store_true")
    args=parser.parse_args()
    throttle(2)
    for name in args.names:movie(output_folder(args.model,name),output_folder(args.dest,name),wood=args.wood)