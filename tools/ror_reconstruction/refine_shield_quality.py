"""Compare silhouettes and colours of both decoded GLBs at the registered cameras."""
import json
import numpy as np
from PIL import Image
from night_hull import native,render
from night_review import playback,similarity
from night_worker import sha
from refine_shield_fit import ROOT, OUT, SOURCE, ASSETS, discover, PixelCentre
from refine_fabric_review import project


def measure():
    seq=PixelCentre(discover(ASSETS)["longsword"])
    lib=native(ROOT)
    data=[playback(k) for k in (SOURCE,OUT/"walk.glb")]
    area=np.empty((2,32,seq.period,2))
    zones=np.empty_like(area)
    pose=np.load(OUT/"posed.npz")
    centres=pose["centres"][:,3]
    o=seq.orbit
    for d in range(32):
        c=centres/o.meters_per_pixel@o.basis(d,30).T
        c[:,:2]+=o.anchor
        for i,m in enumerate(data):
            for k,points in enumerate(project(m,seq,30,d)):
                im=Image.fromarray(render(lib,points,*m[1:4],o.canvas_size))
                ref=seq.frame(d,k)
                area[i,d,k]=similarity(ref,im)
                x,y=c[k,:2].round().astype(int)
                crop=(x-42,y-41,x+44,y+44)
                zones[i,d,k]=similarity(ref.crop(crop),im.crop(crop))
    worst=np.unravel_index(np.argmin(area[1,:,:,0]),area.shape[1:3])
    result=dict(source=sha(SOURCE),target=sha(OUT/"walk.glb"),frames=seq.period*32,
                full_mean=area.mean((1,2)).tolist(),by_view=area.mean(2).tolist(),
                shield_crop_mean=zones.mean((1,2)).tolist(),shield_crop_by_view=zones.mean(2).tolist(),
                keys=["silhouette_iou","rgb_mae_0_255"],order=["old","new"],
                worst=[int(i) for i in worst],minimum=float(area[1,:,:,0].min()))
    print("All",result["full_mean"],"shield box",result["shield_crop_mean"],
          "worst",result["worst"],result["minimum"],flush=True)
    print("D15:20",np.round(area[:,15:21].mean((1,2)),4),flush=True)
    (OUT/"quality.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    np.savez(OUT/"quality.npz",full=area,crop=zones)


if __name__=="__main__":
    measure()
