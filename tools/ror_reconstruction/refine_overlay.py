"""Show the moving faces reported by an independent Blender replay of each GLB."""
import argparse
import json
import subprocess
import numpy as np
from PIL import Image,ImageDraw

from night_hull import native,render
from night_review import font
from night_worker import save,sha,throttle
from refine_source import ROOT,discover,ASSETS,PixelCentre,output_folder
from refine_suite import verified
from refine_highlights import encoder_environment,reel_name
from rig_gltf import read_mesh

TITLES={"villager_miner_carry_stone":"Шахтёр с камнем","villager_miner_carry_gold":"Шахтёр с золотом",
        "villager_fisher_carry":"Рыбак с уловом","villager_hunter_carry":"Охотник с добычей"}
PAPER="#e9f2f6"
GRAY="#a6becd"
CORAL="#ff6672"
MINT="#70e6c1"


class Clip:
    def __init__(self,case,steps):
        folder=output_folder(*case.split("/"))
        if not verified(folder):raise ValueError(case)
        self.info=json.loads((folder/"report.json").read_bytes())
        key=self.info["hashes"]["walk.glb"]
        src=ROOT/"experiments"/"dense"/str(steps)/(key+".npz")
        audit=json.loads(src.with_suffix(".json").read_bytes())
        if audit["glb"]!=key or audit["cache_hash"]!=sha(src):raise ValueError("Cache has changed")
        self.atlas=np.ascontiguousarray(read_mesh(folder/"walk.glb")[-1])
        with np.load(src) as f:
            self.data=f["points"]
            self.faces=f["faces"]
            self.flat=np.arange(self.faces.size,dtype=np.int32).reshape(-1,3)
            self.uv=np.ascontiguousarray(f["uv"].reshape(-1,2))
            self.bounds=f["bounds"]
            self.touch=f["contacts"]
            self.scores=f["counts"][::steps//4]
            if self.scores.tolist()!=json.loads((folder/"geometry.json").read_bytes())["crossing_pairs"]:
                raise ValueError("Mismatched audit")
        if len(self.data)!=len(self.scores):raise ValueError("Missing frames")

    def draw(self,lib,k,projection):
        # Both views use identical orthographic zoom and crop. The red overlay
        # deliberately includes hidden faces, using their actual projected positions.
        p=self.data[k]@projection.T
        p[:,:2]+=[300,433]
        xyz=p[self.faces].reshape(-1,3)
        picture=render(lib,xyz,self.flat,self.uv,self.atlas,600)
        hit=self.touch[self.bounds[k]:self.bounds[k+1]]
        if len(hit):
            mask=render(lib,xyz,np.ascontiguousarray(self.flat[hit]),self.uv,self.atlas,600)[:,:,3]>0
            picture[mask]=[255,65,84,255]
        return Image.fromarray(picture[48:528])


def panel(lib,clips,seq,d,k):
    n=len(clips[0].scores)
    full=Image.new("RGB",(1280,720),"#0d1620")
    draw=ImageDraw.Draw(full)
    draw.text((34,20),TITLES[seq.unit.name],PAPER,font(30,True))
    phase=f"Фаза {k//4+1:02} из {n//4}"
    if k%4:phase+=f"    +{k%4*25}%"
    draw.text((1245,25),f"Ракурс D{d:02}     /     {phase}",GRAY,font(22),anchor="ra")
    draw.line((34,68,1246,68),"#31475a")
    proj=seq.orbit.basis(d,clips[0].info["angle"])*4.85/seq.orbit.meters_per_pixel
    peak=max(1,max(int(c.scores.max()) for c in clips))
    for j,c in enumerate(clips):
        x=24+j*632
        label="После" if j else "До"
        draw.text((x+10,84),label,MINT if j else "#ffca86",font(24,True))
        num=int(c.scores[k])
        draw.text((x+594,86),f"Пар треугольников    {num}",CORAL if num else MINT,font(21,True),anchor="ra")
        pic=c.draw(lib,k,proj)
        full.paste(pic,(x,125),pic)
        y=647
        draw.line((x+10,y,x+590,y),"#375366",width=2)
        for i,v in enumerate(c.scores):
            if not v:continue
            u=x+10+round(580*i/n)
            draw.line((u,y,u,y-3-round(29*v/peak)),CORAL,width=3)
        u=x+10+round(580*k/n)
        draw.line((u,y+5,u,y-36),PAPER,width=2)
    draw.line((640,86,640,650),"#31475a")
    draw.rectangle((34,680,48,694),fill=CORAL)
    draw.text((60,674),"Красным выделены пересекающиеся грани, включая скрытые",GRAY,font(19))
    draw.text((1246,674),f"Blender    /    {n} положений за цикл",GRAY,font(19),anchor="ra")
    return full


def film(title,steps,dirs,items,prior_steps=None):
    if steps<4 or steps%4:raise ValueError('Use a multiple of four samples per key')
    lib=native(ROOT)
    units=discover(ASSETS)
    root=ROOT/"experiments"
    label=reel_name(title,False)
    out=root/(label+".mp4")
    tmp=root/(label+".build.mp4")
    cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1280x720","-r","30",
         "-i","-","-an","-filter_threads","1","-c:v","h264_nvenc","-preset","p4","-tune","hq",
         "-rc","vbr","-cq","16","-b:v","0","-pix_fmt","yuv420p","-movflags","+faststart",str(tmp)]
    chapters=[]
    count=0
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,env=encoder_environment()) as stream:
        for before,after in items:
            pair=[Clip(before,prior_steps or steps),Clip(after,steps)]
            a,b=[c.info for c in pair]
            if any(a[k]!=b[k] for k in ("registration","name","angle","previous_hash")):
                raise ValueError("Cannot compare differently registered models")
            seq=PixelCentre(units[a["name"]])
            if json.loads(json.dumps(seq.manifest()))!=a["registration"]:raise ValueError("Source changed")
            for d in dirs:
                chapters.append(dict(before=before,after=after,hashes=[x["hashes"]["walk.glb"] for x in (a,b)],
                                     start=count,frames=4*seq.period,direction=d))
                print(before,after,d,count,flush=True)
                for k in range(4*seq.period):
                    img=panel(lib,pair,seq,d,k)
                    if k==int(pair[0].scores.argmax()) and d==dirs[0]:
                        img.save(root/(label+"_"+a["name"]+".png"))
                    stream.stdin.write(img.tobytes())
                    count+=1
        stream.stdin.close()
        if stream.wait():raise RuntimeError("Movie encoding failed")
    actual=subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-count_frames",
                "-show_entries","stream=nb_read_frames","-of","csv=p=0",str(tmp)],text=True)
    if int(actual)!=count:raise ValueError("Incomplete diagnostic film")
    tmp.replace(out)
    save(out.with_suffix(".json"),dict(chapters=chapters,fps=30,frames=count,sha256=sha(out)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--pair",nargs=2,action="append",required=True)
    parser.add_argument("--title",required=True)
    parser.add_argument("--steps",type=int,default=8,choices=(8,16))
    parser.add_argument("--prior-steps",type=int,choices=(8,16))
    parser.add_argument("--directions",type=int,nargs="+",default=[16,0],choices=range(32))
    args=parser.parse_args()
    throttle(2)
    film(args.title,args.steps,args.directions,args.pair,args.prior_steps)