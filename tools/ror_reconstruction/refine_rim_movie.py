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


def portrait(a,b,idx,wide):
    """Use a single window for the complete cycle, including all prop tips and feet."""
    xy=np.concatenate((a[:,idx,:2],b[:,idx,:2])).reshape(-1,2)
    lo=np.floor(xy.min(0)-5).astype(int)
    hi=np.ceil(xy.max(0)+6).astype(int)
    w,h=hi-lo
    width=max(121,w,int(np.ceil(h*448/552)))
    height=int(np.ceil(width*552/448))
    x=int((lo[0]+hi[0]-width)//2)
    y=int((lo[1]+hi[1]-height)//2)
    y=min(lo[1],max(wide[1]+2,y))
    close=(x,y,x+width,y+height)
    # The gold frame must stay inside the image, away from the column titles.
    wide=tuple(np.r_[np.minimum(wide[:2],np.array(close[:2])-2),np.maximum(wide[2:],np.array(close[2:])+2)])
    return wide,close


def movie(model,dest,wood=False):
    rec=checked(model,"actors.json")
    before,stage=inputs(model)
    person=rec.get("person",False)
    horse=rec.get("horse",False)
    if horse:
        src=output_folder(rec["rig"],model.name)
        labels=np.load(src/"standing.npz")["roles"]
        rest=np.load(src/"correction.npz")["base"]
        animal=np.char.startswith(labels,"Horse")
    sk=Skin.load(output_folder(rec["rig"],model.name)/"skin.npz")
    centres=sk.joints[controls(sk)]
    dest.mkdir(exist_ok=False,parents=True)
    file=dest/"models.mp4"
    book=[]
    with subprocess.Popen(encoder(file),stdin=subprocess.PIPE,env=encoder_environment()) as stream:
        order=(8,7,9,0,16,24,25,20,28,2) if wood or person else ANGLES
        if horse:order=(0,16,20,28,24,31,2,18,8,30)
        for d in order:
            a,b=before.projected(d),stage.projected(d)
            wide,close=crops(stage.seq,centres,d,a,b)
            kind="person" if person else "wood" if wood else "wheel"
            if horse:
                kind="team"
                selected=animal.copy()
                if model.name=="scythed_chariot":
                    left=labels=="Horse.L"
                    right=labels=="Horse.R"
                    selected=left if a[:,left,2].mean()>a[:,right,2].mean() else right
                window=(rest[:,1]>-76.) if d in (0,16,20,28,24,31) else (rest[:,1]<-118.)
                ids=np.flatnonzero(window&selected)
                wide,close=portrait(a,b,ids,wide)
                if rec.get("plume"):
                    if d in (0,16,20,28,24,31):
                        target=[0.,-33.,79.]
                        w,h=130,160
                    else:
                        target=[0.,-203.,148.]
                        w,h=78,96
                    c=stage.seq.orbit.anchor+(stage.seq.orbit.basis(d,30)@target)[:2]
                    x,y=np.rint(c-[w/2,h/2]).astype(int)
                    close=(x,y,x+w,y+h)
                    wide=tuple(np.r_[np.minimum(wide[:2],np.array(close[:2])-2),np.maximum(wide[2:],np.array(close[2:])+2)])
            elif person:
                ids=np.unique(stage.actors[stage.names[2]][0])
                wide,close=portrait(a,b,ids,wide)
            elif wood:
                # The coupling is best seen in profile. D24 looks through the front rail.
                target=[0.,-33.,84.] if d in (0,16,2) else [0.,43.,106.]
                x,y=np.rint(stage.seq.orbit.anchor+(stage.seq.orbit.basis(d,30)@target)[:2]-[72,89]).astype(int)
                close=(x,y,x+144,y+178)
            key=f"{kind}_{d:02}.png"
            book.append(dict(view=d,start=len(book)*3,kind=kind,poster=key,phase=9))
            for t in range(45):
                shots=[stage.seq.frame(d,t),before.draw(a[t]),stage.draw(b[t]),stage.draw(b[t],1 if horse else 4 if person else 2)]
                images=[Image.fromarray(np.asarray(pic)) for pic in shots]
                title="Движение фигуры" if person else "Рама и кузов" if wood else "Обод и спицы"
                if horse:title="Круп и задние ноги" if d in (0,16,20,28,24,31) else "Передняя часть упряжки"
                if rec.get("plume") and d not in (0,16,20,28,24,31):title="Плюмаж в движении"
                page=poster(images,d,t,"team" if horse else "person" if person else "wheel",
                            wide,close,TITLES[model.name]+"   /   "+title)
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