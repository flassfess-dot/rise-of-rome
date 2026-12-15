"""Show intermediate poses in the actual exported animation against held source sprites."""
import argparse
import json
import subprocess
import numpy as np
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation

from night_hull import native,render
from night_review import font,playback
from night_worker import save,sha,throttle
from refine_highlights import encoder_environment,reel_name
from refine_source import ROOT,ASSETS,PixelCentre,discover,output_folder
from refine_suite import verified
from rig_gltf import read_glb,read_mesh,accessor,TO_GLTF


def window(period,phase,intervals):
    if not 0<=phase<period or not 1<=intervals<=period:raise ValueError("Invalid time window")
    return [((16*phase+i)%(16*period),((16*phase+i+8)//16)%period) for i in range(16*intervals+1)]


class Clip:
    def __init__(self,src,period):
        if not verified(src):raise ValueError("Unverified clip")
        self.report=json.loads((src/"report.json").read_bytes())
        self.digest=self.report["hashes"]["walk.glb"]
        audit=ROOT/"experiments"/"dense"/"16"/(self.digest+".json")
        dense=json.loads(audit.read_bytes())
        if (dense["glb"]!=self.digest or dense["period"]!=period or dense["substeps"]!=16 or
                len(dense["counts"])!=period*16 or sha(audit.with_suffix(".npz"))!=dense["cache_hash"]):
            raise ValueError("Different Blender replay")
        self.contacts=dense["counts"]
        path=src/"walk.glb"
        self.reference=playback(path)[0]
        if len(self.reference)!=period:raise ValueError("Invalid timeline")
        v,_,faces,uv,rgb=read_mesh(path)
        self.v=v.astype(float)
        self.raster=tuple(np.ascontiguousarray(t) for t in (faces,uv,rgb))
        tree,data=read_glb(path)
        def values(index):return accessor(tree,data,index).astype(float)
        part=tree["meshes"][0]["primitives"][0]
        self.ids=values(part["attributes"]["JOINTS_0"]).astype(int)
        self.weights=values(part["attributes"]["WEIGHTS_0"])
        self.shapes=np.array([values(t["POSITION"])@TO_GLTF for t in part.get("targets",[])])
        rig,=tree["skins"]
        self.inv=values(rig["inverseBindMatrices"]).reshape(-1,4,4).transpose(0,2,1)
        joints=rig["joints"]
        parent={c:i for i,node in enumerate(tree["nodes"]) for c in node.get("children",[])}
        slots={node:j for j,node in enumerate(joints)}
        self.parents=[slots.get(parent.get(node),-1) for node in joints]
        if any(p>=j for j,p in enumerate(self.parents)):raise ValueError("Expected topological order")
        n=len(joints)
        self.translation=np.tile([tree["nodes"][j]["translation"] for j in joints],(period+1,1,1))
        quats=np.tile([tree["nodes"][j]["rotation"] for j in joints],(period+1,1,1))
        self.curve=None
        clip,=tree["animations"]
        for channel in clip["channels"]:
            sampler=clip["samplers"][channel["sampler"]]
            times=values(sampler["input"]).ravel()
            if (sampler.get("interpolation","LINEAR")!="LINEAR" or len(times)!=period+1 or
                    not np.allclose(times,np.linspace(0,times[-1],len(times)),atol=.00001)):
                raise ValueError("Unsupported key interpolation")
            result=values(sampler["output"])
            node=channel["target"]["node"]
            kind=channel["target"]["path"]
            if kind=="rotation":quats[:,slots[node]]=result
            elif kind=="translation":self.translation[:,slots[node]]=result
            elif kind=="weights":self.curve=result.reshape(period+1,len(self.shapes))
            else:raise ValueError("Unsupported channel")
        self.rotation=Rotation.from_quat(quats.reshape(-1,4)).as_matrix().reshape(period+1,n,3,3)
        delta=self.rotation[:-1].transpose(0,1,3,2)@self.rotation[1:]
        self.axis=Rotation.from_matrix(delta.reshape(-1,3,3)).as_rotvec().reshape(period,n,3)

    def pose(self,t):
        phase,rem=divmod(t,16)
        u=rem/16.
        def linear(x):return (1.-u)*x[phase]+u*x[phase+1]
        mats=np.tile(np.eye(4),(len(self.parents),1,1))
        mats[:,:3,3]=linear(self.translation)
        mats[:,:3,:3]=self.rotation[phase]@Rotation.from_rotvec(u*self.axis[phase]).as_matrix()
        for i,p in enumerate(self.parents):
            if p>=0:mats[i]=mats[p]@mats[i]
        field=mats@self.inv
        v=self.v
        if self.curve is not None:v=v+np.einsum("k,kij->ij",linear(self.curve),self.shapes)
        world=field[self.ids]
        posed=np.einsum("vbkj,vj->vbk",world[:,:,:3,:3],v@TO_GLTF.T)+world[:,:,:3,3]
        xyz=(posed*self.weights[:,:,None]).sum(1)@TO_GLTF
        if not rem and not np.allclose(xyz,self.reference[phase],atol=.00001):
            raise ValueError("GLB key does not match the main film")
        return xyz

    def frame(self,lib,orbit,xyz,d):
        projected=(xyz/orbit.meters_per_pixel)@orbit.basis(d,self.report["angle"]).T
        projected[:,:2]+=orbit.anchor
        return Image.fromarray(render(lib,projected,*self.raster,orbit.canvas_size))


def detail_crop(path,orbit,angle,d):
    """Fixed camera window around the full projected feature throughout the cycle."""
    if path.ndim!=3 or path.shape[1:]!=(2,3) or not np.isfinite(path).all():
        raise ValueError("Invalid contour endpoints")
    xy=path.reshape(-1,3)@orbit.basis(d,angle)[:2].T+orbit.anchor
    lo,hi=xy.min(0),xy.max(0)
    x,y=np.rint(.5*(lo+hi)).astype(int)
    pad=max(60,int(np.ceil(.5*(hi-lo).max()))+17)
    return (x-pad,y-pad,x+pad,y+pad)


def draw(seq,d,t,nearest,models,counts,crop=None):
    phase,sub=divmod(t,16)
    im=Image.new("RGB",(1440,640),"#0d1620")
    pen=ImageDraw.Draw(im)
    caption="Шаг крупным планом" if crop is None else "Тонкие детали"
    pen.text((28,20),f"{seq.unit.name}   /   {caption}","#eef3f6",font(27,True))
    pen.text((1412,24),f"D{d:02}     /     Фаза {phase+1:02}  +  {sub:02}/16     /     Замедление ×16","#abd3e4",font(21),anchor="ra")
    pen.line((28,67,1412,67),"#344353")
    x,y=map(round,seq.orbit.anchor)
    if crop is None:crop=(x-71,y-96,x+71,y+46)
    for i,frame in enumerate([seq.frame(d,nearest),*models]):
        center=240+480*i
        pic=frame.crop(crop).resize((456,456),Image.Resampling.BICUBIC)
        im.paste(pic,(center-228,82),pic)
        color=["#eef3f6","#ffbf78","#7ee7c0"][i]
        pen.text((center,568),["Оригинал","До","После"][i],color,font(24,True),anchor="mm")
        note=f"Ближайшая фаза {nearest+1:02}" if not i else f"Пересечений на всей модели   {counts[i-1]}"
        pen.text((center,606),note,"#bbccda",font(19),anchor="mm")
        if i:pen.line((center-240,86,center-240,613),"#283948")
    return im


def slow(name,before,after,title,start,intervals,views,detail=False):
    root=ROOT/"experiments"
    label=reel_name(title,False)
    out=root/(label+".mp4")
    if out.exists():raise FileExistsError(out)
    tmp=out.with_suffix(".build.mp4")
    seq=PixelCentre(discover(ASSETS)[name])
    lib=native(ROOT)
    clips=[Clip(output_folder(v,name),seq.period) for v in (before,after)]
    for clip in clips:
        if (clip.report["registration"]!=json.loads(json.dumps(seq.manifest())) or
                clip.report["angle"]!=clips[0].report["angle"]):raise ValueError("Camera mismatch")
    if detail:
        path=np.load(output_folder(after,name)/"line-fit.npy")
        if len(path)!=seq.period:raise ValueError("Incomplete contour track")
    pairs=window(seq.period,start,intervals)
    samples=[[clip.pose(t) for t,_ in pairs] for clip in clips]
    cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1440x640",
         "-r","30","-i","-","-an","-filter_threads","1","-c:v","h264_nvenc",
         "-preset","p4","-tune","hq","-rc","vbr","-cq","16","-b:v","0","-pix_fmt","yuv420p",
         "-movflags","+faststart",str(tmp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,env=encoder_environment()) as stream:
        for d in views:
            crop=detail_crop(path,seq.orbit,clips[1].report["angle"],d) if detail else None
            for i,(t,nearest) in enumerate(pairs):
                pics=[clip.frame(lib,seq.orbit,poses[i],d) for clip,poses in zip(clips,samples)]
                frame=draw(seq,d,t,nearest,pics,[clip.contacts[t] for clip in clips],crop)
                stream.stdin.write(frame.tobytes())
        stream.stdin.close()
        if stream.wait():raise RuntimeError("Movie encoding failed")
    count=int(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-count_frames",
                  "-show_entries","stream=nb_read_frames","-of","csv=p=0",str(tmp)],text=True))
    if count!=len(pairs)*len(views):raise ValueError("Incomplete clip")
    tmp.replace(out)
    save(out.with_suffix(".json"),dict(name=name,views=views,frames=count,fps=30,steps=16,pairs=pairs,detail=detail,
         sha256=sha(out),sources=[c.digest for c in clips],contacts=[[c.contacts[t] for t,_ in pairs] for c in clips]))
    print(out,count)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("before")
    parser.add_argument("after")
    parser.add_argument("title")
    parser.add_argument("--start",type=int,required=True,help="First zero-based phase")
    parser.add_argument("--intervals",type=int,default=3)
    parser.add_argument("--views",nargs="+",type=int,choices=range(32),default=[0,16,24,8])
    parser.add_argument("--detail",action="store_true",help="Focus on the tracked narrow feature")
    throttle(2)
    slow(**vars(parser.parse_args()))