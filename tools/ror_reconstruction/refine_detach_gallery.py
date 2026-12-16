"""Show the detached files directly, including the clean deck when nobody stands on it."""
import argparse

import numpy as np
from PIL import Image

from night_hull import native,render
from night_worker import save,sha,throttle
from refine_cart_gallery import UNITS,PHASE
from refine_detach_review import model,load,checked,VIEWS
from refine_source import ROOT,discover,ASSETS,output_folder

LAYERS=(2,3,5)
TIMBERS=("Wooden floor","Wooden frame","Hitch","Drawbar")


def stills(edition):
    units=discover(ASSETS)
    lib=native(ROOT)
    size=432
    for name in UNITS:
        folder=output_folder(edition,name)
        if (folder/"detached.json").exists():raise FileExistsError(folder/"detached.json")
        seq,positions,(_,cart,driver),record=model(folder,units[name])
        layers=(*LAYERS,4) if "lining" in load(folder/"split.json") else LAYERS
        views={k:Image.new("RGB",(8*size,4*size),"#121c27") for k in layers}
        margin=(seq.orbit.canvas_size-size)//2
        for d in range(32):
            q=positions[PHASE]@seq.orbit.basis(d,30).T
            q[:,:2]=(q[:,:2]+seq.orbit.anchor-margin+.5)*2.-.5
            for key,canvas in views.items():
                ids,f,uv,rgb,parts=driver if key==3 else cart
                if key==4:f=f[parts=="Painted box"]
                if key==5:f=f[np.isin(parts,TIMBERS)]
                if not len(f):raise ValueError("Missing surface")
                im=Image.fromarray(render(lib,q[ids],np.ascontiguousarray(f),uv,rgb,2*size))
                tile=Image.new("RGB",im.size,"#121c27")
                tile.paste(im,(0,0),im)
                canvas.paste(tile.resize((size,size),Image.Resampling.LANCZOS),(d%8*size,d//8*size))
        files={}
        for key,image in views.items():
            dest=folder/f"piece{key}.webp"
            image.save(dest,method=3,quality=95)
            files[dest.name]=sha(dest)
        save(folder/"detached.json",dict(files=files,phase=PHASE,source=record))
        print("Detached sheets",name,flush=True)


def entries(folder,movie):
    info=load(folder/"separate.json")
    if (info["period"]!=45 or info["views"]!=VIEWS or set(info["checks"])!=set(UNITS)
            or set(info["files"])!={"separate.mp4","separate00.png","separate24.png"}
            or any(sha(folder/f)!=h for f,h in info["files"].items())):
        raise ValueError("Check detached video")
    files=[folder/"separate.json",*(folder/f for f in info["files"])]
    wall=None
    if (folder/"lining.json").is_file():
        wall=load(folder/"lining.json")
        if (set(wall["units"])!=set(UNITS) or wall["files"]!={"lining.png":sha(folder/"lining.png")}):
            raise ValueError("Check lining comparison")
        files.extend([folder/"lining.json",folder/"lining.png"])
    for name in UNITS:
        src=folder/name
        proof=checked(src)
        still=load(src/"detached.json")
        split=load(src/"split.json")
        if ("lining" in split)!=(wall is not None):raise ValueError("Missing or unexpected lining")
        layers=LAYERS
        if wall is not None:
            layers=(*LAYERS,4)
            check=wall["units"][name]
            if (check["source"]!=proof or check["lining"]!=split["lining"]
                    or check["samples"]<100 or check["views"]!=32):
                raise ValueError("Unverified lining")
        if (info["checks"][name]!=proof or proof["assembly"]!=movie["sources"][name][1]
                or still["source"]!=proof or still["phase"]!=PHASE
                or set(still["files"])!={f"piece{k}.webp" for k in layers}):
            raise ValueError("Check standalone assets")
        files.extend(src/p for p in proof["files"])
        files.append(src/"detached.json")
        for p,h in still["files"].items():
            if sha(src/p)!=h:raise ValueError("Changed layer")
            with Image.open(src/p) as image:
                image.load()
                if image.size!=(3456,1728):raise ValueError("Missing detached view")
            files.append(src/p)
    return files


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("edition")
    args=parser.parse_args()
    throttle(1)
    stills(args.edition)