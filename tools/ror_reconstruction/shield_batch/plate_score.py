"""Compare both decoded GLBs against the same individual direction frames."""
import json
import numpy as np
from plate_solid import settings,SHAPES
from watchmesh import ROOT,native
from PIL import Image
from night_review import playback,similarity
from night_hull import render
from night_worker import sha

def measure(nm):
    cfg=settings(nm)
    d=cfg.dest
    data=np.load(d/'observed.npz')
    ref,scale,anchor,basis=[data[k] for k in ('ref','scale','anchor','basis')]
    n=ref.shape[1]
    lib=native(ROOT)
    models=[playback(k) for k in (cfg.path,d/"walk.glb")]
    area=np.empty((2,32,n,2))
    zones=np.empty_like(area)
    pose=np.load(d/"posed.npz")
    centres=pose["centres"][:,3]
    for view,b in enumerate(basis):
        c=centres@b[:2].T/scale+anchor
        for i,m in enumerate(models):
            for k,frame in enumerate(m[0]):
                p=frame@b.T/scale
                p[:,:2]+=anchor
                im=Image.fromarray(render(lib,p,*m[1:4],ref.shape[2]))
                source=Image.fromarray(ref[view,k])
                area[i,view,k]=similarity(source,im)
                x,y=c[k].round().astype(int)
                size=int(np.ceil(max(cfg.w,cfg.h)/scale+7))
                crop=(x-size,y-size,x+size,y+size)
                zones[i,view,k]=similarity(source.crop(crop),im.crop(crop))
    worst=np.unravel_index(np.argmin(area[1,:,:,0]),area.shape[1:3])
    drop=zones[1,:,:,0]-zones[0,:,:,0]
    poor=np.unravel_index(np.argmin(drop),drop.shape)
    result=dict(source=sha(cfg.path),target=sha(d/"walk.glb"),frames=n*32,
                full_mean=area.mean((1,2)).tolist(),by_view=area.mean(2).tolist(),
                shield_crop_mean=zones.mean((1,2)).tolist(),shield_crop_by_view=zones.mean(2).tolist(),
                keys=["silhouette_iou","rgb_mae_0_255"],order=["old","new"],
                worst=[int(i) for i in worst],minimum=float(area[1,:,:,0].min()),
                worst_change=[int(i) for i in poor],delta_min=float(drop.min()))
    print(nm,np.round(result['full_mean'],4),np.round(result['shield_crop_mean'],4),worst,poor,round(drop.min(),3),flush=True)
    (d/"quality.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    np.savez(d/"quality.npz",full=area,crop=zones)

def run(names=SHAPES):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as pool:list(pool.map(measure,names))
