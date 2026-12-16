"""Same camera and phase for the unobstructed pair reference and both horse imports."""
import argparse
import subprocess

import numpy as np
from PIL import Image

from night_worker import save,sha,throttle
from refine_actor_movie import encoder,probe,poster
from refine_actor_verify import decode
from refine_action_bundle import checked
from refine_flank_audit import align
from refine_rim_audit import inputs
from refine_rim_movie import TITLES
from refine_silhouette_review import encoder_environment
from refine_source import output_folder,discover,ASSETS,PixelCentre


def window(seq,d,a,b,kind):
    # A common projection and crop for all four panes, fixed across the clip.
    if kind=="team":point,w,h=[0.,-33.,79.],144,178
    else:point,w,h=[0.,-62.,93.],144,178
    center=seq.orbit.anchor+(seq.orbit.basis(d,30)@point)[:2]
    x,y=np.rint(center-[w/2,h/2]).astype(int)
    lo=np.floor(np.minimum(a[:,:,:2].min((0,1)),b[:,:,:2].min((0,1)))-12).astype(int)
    hi=np.ceil(np.maximum(a[:,:,:2].max((0,1)),b[:,:,:2].max((0,1)))+13).astype(int)
    wide=tuple(np.r_[np.minimum(lo,[x-2,y-2]),np.maximum(hi,[x+w+2,y+h+2])])
    return wide,(x,y,x+w,y+h)


def movie(model,dest):
    rec=checked(model,"actors.json")
    before,stage=inputs(model)
    pair=PixelCentre(discover(ASSETS)["scythed_chariot"])
    if stage.shade is None:raise ValueError("Missing shading")
    dest.mkdir(exist_ok=False,parents=True)
    file=dest/"models.mp4"
    book=[]
    with subprocess.Popen(encoder(file),stdin=subprocess.PIPE,env=encoder_environment()) as stream:
        order=[("flank",(16,0,18,30)),("coat",(15,1,19,29)),("team",(16,0,20,28,24))]
        for kind,directions in order:
            title={"flank":"Бок коня из парной упряжки как образец",
                   "coat":"Конь с упряжью отдельно и в сборке","team":"Круп и задние ноги"}[kind]
            for d in directions:
                a,b=before.projected(d),stage.projected(d)
                wide,close=window(stage.seq,d,a,b,kind)
                key=f"{kind}_{d:02}.png"
                book.append(dict(view=d,start=len(book)*3,kind=kind,poster=key,phase=9))
                for t in range(45):
                    ref=stage.seq.frame(d,t)
                    if kind=="flank":
                        x,y=align(stage.seq,pair,d)
                        ref=pair.frame(d,t).crop((x,y,x+ref.width,y+ref.height))
                    if kind=="team":shots=[ref,before.draw(a[t]),stage.draw(b[t]),stage.draw(b[t],1)]
                    else:shots=[ref,before.draw(a[t],1),stage.draw(b[t],1),stage.draw(b[t])]
                    images=[Image.fromarray(np.asarray(pic)) for pic in shots]
                    page=poster(images,d,t,kind,wide,close,TITLES[model.name]+"   /   "+title)
                    if t==8:page.save(dest/key)
                    stream.stdin.write(page.tobytes())
        stream.stdin.close()
        if stream.wait():raise ValueError("Movie failed")
    meta=probe(file,len(book))
    errors=decode(dest,dict(chapters=book))
    save(dest/"video.json",dict(files={p.name:sha(p) for p in dest.iterdir()},chapters=book,stream=meta,
         donor=sha(pair.unit.sheet),reference=rec["original"],model=sha(model/"actors.json"),decoded=errors))
    print(model.name,meta,max(errors),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("dest")
    parser.add_argument("names",nargs="+")
    args=parser.parse_args()
    throttle(2)
    for name in args.names:movie(output_folder(args.model,name),output_folder(args.dest,name))