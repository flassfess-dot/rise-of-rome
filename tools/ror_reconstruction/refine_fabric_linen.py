"""Preserve the priest's waist, ankle and seam colours while recovering local contrast."""
import argparse
from PIL import Image
from night_worker import save,sha
from refine_action_bundle import checked
from refine_fabric import load,inventory,light,discover,ASSETS
from refine_fabric_riders import bind
from refine_source import output_folder
from refine_texture_detail import observe,quality
from refine_robe_linen import measure,transitions,border
from refine_contours import gpu
from scipy import ndimage as ndi
import torch,numpy as np

def masks(path,tri,uv):
    with np.load(path.parent/"surface.npz") as surf:
        split=surf["split"]
    pairs,codes=transitions(split,tri,uv)
    freeze=np.zeros((1024,1024),bool)
    for code in (1,2):
        a,b=border(uv,pairs,codes,code)
        x,y=np.rint(a).astype(int).T
        freeze[y,x]=True
    body=np.zeros((2048,2048),np.float32)
    body[:1024,:1024]=np.clip((ndi.distance_transform_edt(~freeze)-2.)/10.,0.,1.)
    x,y=torch.meshgrid(torch.arange(2048,device='cuda'),torch.arange(2048,device='cuda'),indexing="xy")
    cloth=(((x-1040).clamp(min=0)/50).clamp(max=1.)*((2031-x)/50).clamp(0,1)*((y-100)/80).clamp(0,1)*((867-y)/80).clamp(0,1))[:,:,None]
    return gpu(body)[:,:,None],cloth


def improves(prior,after,old,new):
    return (after["mae"]<prior["mae"] and after["edge_mae"]<prior["edge_mae"] and
            after["contrast"]>prior["contrast"] and after["motion"]<prior["motion"] and
            after["noise"]<prior["noise"] and after["still"]<prior["still"] and
            after["jumps"]<prior["jumps"] and new["robe"]["jumps"]<.65*old["robe"]["jumps"] and
            new["body"]["jumps"]<old["body"]["jumps"] and new["roughness"]<.7)


def finish(source,dest):
    rec=checked(source,"detail.json")
    path,seq,angle,data=load("priest",inventory()["priest"],discover(ASSETS))
    if sha(path)!=rec["source"] or sha(seq.unit.sheet)!=rec["sheet"]:raise ValueError("Check prior")
    r,links=observe(seq,angle,data)
    old=gpu(data[3])
    body,cloth=masks(path,data[1],data[2])
    soft=bind(data[3],r,links,4.25,8.,4.8,1.1)
    fine=bind(data[3],r,links,1.8,13.2,5.2,.72)
    rgb=(old+(soft-old)*cloth+(fine-old)*body*.88).round()
    locked=(body+cloth).squeeze(2)==0.
    if not torch.equal(old[locked],rgb[locked]):raise ValueError("Modified seam")
    # measure reads the forward link in the second column.
    temporal=links[:,[0,0]]
    previous=measure(old,r,temporal)
    current=measure(rgb,r,temporal)
    result=quality(rgb,r,links)
    print(result,current["robe"],current["roughness"],flush=True)
    if not improves(rec["before"],result,previous,current):raise ValueError("Keep the linen atlas")
    dest.mkdir(exist_ok=False,parents=True)
    Image.fromarray(rgb.byte().cpu().numpy()).save(dest/"base.png")
    save(dest/"detail.json",dict(rec,selection="linen",after=result,prior=sha(source/"detail.json"),
         previous=previous,current=current,files={"base.png":sha(dest/"base.png")}))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("choices")
    cli.add_argument("output")
    args=cli.parse_args()
    light()
    finish(output_folder(args.choices,"priest"),output_folder(args.output,"priest"))