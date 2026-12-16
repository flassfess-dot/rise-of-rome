"""Generate an offline orthographic WebGL inspector with 32 directions and 45 full poses."""
import argparse
import base64
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from PIL import Image

from night_worker import save,sha,throttle
from refine_actor_stage import Stage
from refine_action_bundle import checked
from refine_chariot_page import link
from refine_source import ASSETS,discover,output_folder,PixelCentre
from refine_waist_sources import cameras


W,H=448,384


def controls(seq):
    o=seq.orbit
    _,off=cameras(seq)
    views=[]
    for d in range(32):
        basis=o.basis(d,30)
        center=np.array(o.anchor)+(basis@np.array([0.,-37.,98.]))[:2]
        lo=np.rint(center-[W/2,H/2]).astype(int)
        detail=np.int32(np.array(o.anchor)+.5)+off[d]+80-lo
        views.append(dict(view=d,lo=lo.tolist(),detail=detail.tolist(),basis=basis.tolist(),
                          offset=(np.array(o.anchor)-lo).tolist()))
    return views


def references(folder,unit):
    folder.mkdir(exist_ok=False,parents=True)
    seq=PixelCentre(unit)
    views=controls(seq)
    for view in views:
        d=view["view"]
        page=Image.new("RGBA",(W*5,H*9))
        x,y=view["lo"]
        if unit.name!="chariot_archer":
            # Recenter the camera once per direction. Never follow the animation.
            boxes=np.array([seq.frame(d,t).getbbox() for t in range(45)])
            lo=(boxes[:,:2].min(0)+boxes[:,2:].max(0)-[W,H])//2
            view["detail"]=(np.asarray(view["detail"])+[x,y]-lo).tolist()
            view["offset"]=(np.array(seq.orbit.anchor)-lo).tolist()
            view["lo"]=lo.tolist()
            x,y=view["lo"]
        miss=0
        for t in range(45):
            im=seq.frame(d,t)
            a,b,c,h=im.getbbox()
            miss=max(miss,x-a,y-b,c-x-W,h-y-H)
            page.paste(im.crop((x,y,x+W,y+H)),(t%5*W,t//5*H))
        if miss:raise ValueError("Incomplete original "+str((d,miss)))
        file=folder/f"d{d:02}.webp"
        page.save(file,lossless=True,method=0)
        if not np.array_equal(np.asarray(Image.open(file).convert("RGBA")),np.asarray(page)):
            raise ValueError("Original pixels changed")
        view["file"]=link(file)
        if not d%8:print("camera",d,flush=True)
    save(folder/"references.json",dict(w=W,h=H,views=views,asset=sha(unit.sheet),
         files={p.name:sha(p) for p in folder.iterdir()}))


def encode(x):
    return base64.b64encode(x).decode("ascii")


def publish(src,model,report,movie,ref,dest):
    rec=checked(model,"actors.json")
    check=checked(report,"audit.json")
    film=checked(movie,"video.json")
    views=checked(ref,"references.json")
    stage=Stage(src,model)
    if (check["source"]!=sha(model/"actors.json") or film["model"]!=check["source"]
            or views["asset"]!=sha(stage.seq.unit.sheet) or views["w"]!=W or views["h"]!=H):
        raise ValueError("Check viewer sources")
    dest.mkdir(exist_ok=False,parents=True)
    pack=[]
    for name,(ids,tri,uv,image) in stage.actors.items():
        png=BytesIO()
        Image.fromarray(image).save(png,format="PNG",compress_level=2)
        pack.append(dict(actor=name,uv=encode(uv.astype("<f4")),ids=encode(ids.astype("<u4")),
                         tri=encode(tri.astype("<u4")),atlas=encode(png.getvalue())))
    for index,texture in enumerate((stage.shade,stage.plate)):
        if texture is not None:
            png=BytesIO()
            Image.fromarray(texture).save(png,format="PNG",compress_level=2)
            pack[index]["contact"]=encode(png.getvalue())
    wheel="rims" in check
    wood="wood" in check
    person="person" in check
    horse="horse" in check
    motion=stage.positions
    if "previous" in rec:
        prior=output_folder(rec["parent"],src.name)
        original=output_folder(rec["previous"],src.name)
        signature=sha(original/"actors.json")
        if (check.get("previous",rec.get("original"))!=signature or film["reference"]!=signature):
            raise ValueError("Check prior actors")
        old=Stage(prior,original)
        parts=(["chariot","horse"] if "clearance" in rec else ["chariot"]) if wheel or wood else ["horse"]
        if person:parts=[stage.names[2]]
        for part in parts:
            ids,tri,uv,image=old.actors[part]
            unique,index=np.unique(ids,return_inverse=True)
            png=BytesIO()
            Image.fromarray(image).save(png,format="PNG",compress_level=2)
            pack.append(dict(actor="previous",layer=old.names.index(part),uv=encode(uv.astype("<f4")),
                             ids=encode((index+motion.shape[1]).astype("<u4")),
                             tri=encode(tri.astype("<u4")),atlas=encode(png.getvalue())))
            texture={"chariot":old.plate,"horse":old.shade}.get(part)
            if texture is not None:
                png=BytesIO()
                Image.fromarray(texture).save(png,format="PNG",compress_level=2)
                pack[-1]["contact"]=encode(png.getvalue())
            motion=np.concatenate([motion,old.positions[:,unique]],axis=1)
        if wheel:
            from refine_fit import Skin
            from refine_rolling import controls as joints
            sk=Skin.load(src/"skin.npz")
            centres=sk.joints[joints(sk)]
        for v in views["views"]:
            basis=np.asarray(v["basis"])
            side=0.
            if horse and src.name=="scythed_chariot":
                side=54. if basis[2,0]>=0 else -54.
            hip=np.array([side,-33.,68.])
            v["hip"]=(v["offset"]+(basis@hip)[:2]).tolist()
            if wheel:
                projected=centres@basis.T
                v["detail"]=(v["offset"]+projected[projected[:,2].argmax(),:2]).tolist()
            elif horse:
                head=[0.,-204.,143.] if rec.get("plume") else [side,-159.,85.]
                if rec.get("flank"):head=[0.,-64.,95.]
                v["detail"]=(v["offset"]+(basis@np.array(head))[:2]).tolist()
            elif person:
                target=np.array([0.,25.,158.] if src.name=="chariot_archer" else [0.,52.,162.])
                v["detail"]=(v["offset"]+(basis@target)[:2]).tolist()
            elif wood:
                target=np.array([0.,-33.,84.] if v["view"] in (0,16,2) else [0.,43.,106.])
                v["detail"]=(v["offset"]+(basis@target)[:2]).tolist()
            else:v["detail"]=v["hip"]
    positions=np.rint(motion*64)
    if abs(positions).max()>=32767:raise ValueError("Pose exceeds playback range")
    data=dict(unit=src.name,wheel=wheel,wood=wood,person=person,horse=horse,flank=rec.get('flank',False),plume=rec.get('plume',False),actors=pack,motion=encode(positions.astype("<i2")),count=positions.shape[1],views=views["views"],
              paths={key:link(model/(key+".glb")) for key in (*stage.names,"assembly")},
              ms=stage.seq.unit.ms,video=link(movie/"models.mp4"),poster=link(movie/(film["chapters"][0]["poster"] if person or horse else "wood_08.png" if wood else "wheel_00.png" if wheel else "rear_24.png")),
              chapters=film["chapters"],summary=check["summary"],rear=check["rear"],checks=rec["checks"])
    template=Path(__file__).with_name("actor_viewer.html").read_text(encoding="utf-8")
    page=template.replace("__DATA__",json.dumps(data,ensure_ascii=False,separators=(",",":")))
    (dest/"index.html").write_text(page,encoding="utf-8")
    save(dest/"review.json",dict(source=check["source"],original=sha(ref/"references.json"),
         video=sha(movie/"video.json"),files={"index.html":sha(dest/"index.html")}))
    print(dest,len(page))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--references")
    parser.add_argument("--unit",default="chariot_archer")
    parser.add_argument("folders",nargs="*")
    args=parser.parse_args()
    throttle(2)
    unit=discover(ASSETS)[args.unit]
    if args.references:references(output_folder(args.references,unit.name),unit)
    else:publish(*(output_folder(path,unit.name) for path in args.folders))