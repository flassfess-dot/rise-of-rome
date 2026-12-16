"""Check the side of the open gap throughout a cycle and decode each MP4 chapter."""
import argparse
import subprocess
import numpy as np
from PIL import Image

from night_worker import save,sha,throttle
from refine_actor_stage import Stage
from refine_action_bundle import checked
from refine_source import output_folder
from refine_waist_sources import cameras


def gaps(q):
    return np.stack([np.sum(~q[:,54:78,39:64],(1,2)),np.sum(~q[:,54:78,92:113],(1,2))],axis=1)


def compare(stage,ref):
    cam=cameras(stage.seq)[0][24]
    def test(objects):
        return np.array([stage.draw(p@cam[:,:3].T+cam[:,3],objects,160)[:,:,3]>127 for p in stage.positions])
    all_=test(7)
    cart=test(2)
    with_horse=test(3)
    human=test(4)
    roi=np.s_[:,54:78,39:113]
    err=(all_^ref)[roi].sum((1,2))
    q=gaps(ref)
    r=gaps(all_)
    a=q[:,0]-q[:,1]
    b=r[:,0]-r[:,1]
    minimum=int(((~cart)&with_horse&(~human)&ref)[roi].sum((1,2)).min())
    if not minimum or not np.ptp(a) or not np.ptp(b):raise ValueError("Check alternating motion")
    return dict(same=int(np.sum(a*b>0)),corr=float(np.corrcoef(a,b)[0,1]),error=float(err.mean()),
                worst=int(err.argmax()+1),minimum=minimum,ref=q.tolist(),assembly=r.tolist(),errors=err.tolist())


def decode(movie,clip):
    # Frame 9 at 15 poses/s appears at frames 16 and 17 in each 30 fps chapter.
    raw=subprocess.check_output(["ffmpeg","-v","error","-threads","2","-i",str(movie/"models.mp4"),
        "-filter_threads","1","-vf",r"select=eq(mod(n\,90)\,16)","-fps_mode","passthrough",
        "-pix_fmt","rgb24","-f","rawvideo","-"])
    images=np.frombuffer(raw,np.uint8).reshape(len(clip["chapters"]),1080,1920,3)
    errors=[]
    for frame,entry in zip(images,clip["chapters"],strict=True):
        expected=np.asarray(Image.open(movie/entry["poster"])).astype(np.int16)
        errors.append(float(np.abs(frame-expected).mean()))
    if max(errors)>4.:raise ValueError("Check decoded movie "+str(errors))
    return errors


def run(observations,src,model,movie,dest):
    rec=checked(movie,"video.json")
    if rec["model"]!=sha(model/"actors.json"):raise ValueError("Incorrect video")
    stage=Stage(src,model)
    refs=np.load(observations/"walk_4.npy",mmap_mode="r")[24,:,:,:,3]>127
    proof=compare(stage,refs)
    errors=decode(movie,rec)
    dest.mkdir(exist_ok=False,parents=True)
    save(dest/"checks.json",dict(source=rec["model"],frames=sha(observations/"walk_4.npy"),
         video=sha(movie/"video.json"),sides=proof,chapters=errors))
    print(proof["same"],proof["corr"],proof["minimum"],len(errors),max(errors),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for arg in ("samples","src","model","movie","output"):parser.add_argument(arg)
    args=parser.parse_args()
    throttle(2)
    run(*(output_folder(path,"chariot_archer") for path in (args.samples,args.src,args.model,args.movie,args.output)))