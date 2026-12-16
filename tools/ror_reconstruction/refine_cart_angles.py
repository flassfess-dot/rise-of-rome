"""A frame-accurate full-unit comparison in all directions with local chapter navigation."""
import argparse
import csv
import json
import subprocess

import numpy as np

from night_hull import native
from night_review import pairs,playback
from night_worker import sha,save,throttle
from refine_export import still,metrics
from refine_source import discover,ASSETS,PixelCentre,output_folder,ROOT
from refine_suite import verified


def read(src):
    scores=np.asarray(json.loads((src/"scores.json").read_bytes())["values"])[:,:,1,:]
    if scores.shape!=(32,45,3) or not np.isfinite(scores).all():raise ValueError("Check pose scores")
    return scores


def record(src,folder):
    info=json.loads((src/"standing.json").read_bytes())["finish"]
    previous=output_folder(info["version"],src.name)
    if not verified(src) or not verified(previous) or sha(previous/"walk.glb")!=info["source"]:
        raise ValueError("Unexpected comparison rig")
    lib=native(ROOT)
    seq=PixelCentre(discover(ASSETS)[src.name])
    sources=[previous,src]
    before,after=[playback(u/"walk.glb") for u in sources]
    stats=np.stack([read(u) for u in sources],axis=2)
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/"angles.mp4"
    tmp=folder/"angles.build.mp4"
    if file.exists():raise FileExistsError(file)
    args=["ffmpeg","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s","1440x600",
          "-r","15","-i","-","-an","-filter_threads","1","-vf","fps=30","-c:v","libx264",
          "-threads","2","-preset","veryfast","-g","90","-keyint_min","90","-sc_threshold","0",
          "-crf","15","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    n=0
    with subprocess.Popen(args,stdin=subprocess.PIPE) as stream:
        for d in range(32):
            left=pairs(lib,seq,before,30,d)
            right=pairs(lib,seq,after,30,d)
            for p,((original,a),(_,b)) in enumerate(zip(left,right,strict=True)):
                row=stats[d,p]
                if not np.allclose([metrics(original,a),metrics(original,b)],row,rtol=0.,atol=1.e-7):
                    raise ValueError(f"Different frame at {d} / {p}")
                frame=still("Колесница с лучником",d,p,45,original,a,b,row)
                stream.stdin.write(frame.tobytes())
                n+=1
            if d%4==3:print("Full views",d+1,flush=True)
        stream.stdin.close()
        if stream.wait():raise ValueError("Cannot write the full sequence")
    count=int(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=nb_read_frames","-of","csv=p=0",str(tmp)],text=True))
    if n!=1440 or count!=n*2:raise ValueError("Lost frames")
    tmp.replace(file)
    csvfile=folder/"angles.csv"
    with csvfile.open("x",encoding="utf-8-sig",newline="") as out:
        writer=csv.writer(out,delimiter=";")
        writer.writerow(["Ракурс","Фаза","Секунды","Силуэт до, %","Силуэт после, %","Разница, п. п.",
                         "Нижняя треть до, %","Нижняя треть после, %","Ошибка RGB до","Ошибка RGB после"])
        for d,view in enumerate(stats):
            for p,(a,b) in enumerate(view):
                values=[a[0]*100,b[0]*100,(b[0]-a[0])*100,a[1]*100,b[1]*100,a[2],b[2]]
                writer.writerow([f"D{d:02}",p+1,round(d*3+p/15.,6),*[round(v,5) for v in values]])
    save(folder/"angles.json",dict(files={p.name:sha(p) for p in (file,csvfile)},frames=count,views=32,period=45,
         sources=[sha(u/"walk.glb") for u in sources],values=stats.round(8).tolist()))
    print("Full review",file,count,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("version")
    parser.add_argument("output")
    args=parser.parse_args()
    throttle(2)
    record(*[output_folder(ver,"chariot_archer") for ver in (args.version,args.output)])