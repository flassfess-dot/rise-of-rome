"""Diagnostic only: estimate residual error after allowing local vertex adjustments."""
import argparse
import time
import os
import numpy as np
import trimesh
import torch

from night_worker import throttle
from refine_source import output_folder,PixelCentre,ASSETS,discover
from refine_contours import Silhouettes,edge_faces,gpu
from refine_contact import detect
from refine_fit import Skin

def setup(version,name):
    seq=PixelCentre(discover(ASSETS)[name])
    path=output_folder(version,name)
    import json
    report=json.loads((path/"report.json").read_bytes())
    if report["registration"]!=json.loads(json.dumps(seq.manifest())):
        raise ValueError("Registration mismatch")
    surf=np.load(path/"surface.npz")
    m=trimesh.Trimesh(surf["v"],surf["f"],process=False)
    skin=Skin.load(path/"skin.npz")
    model=Silhouettes(seq,report["angle"],m)
    xyz=gpu(skin.points(m.vertices))
    return model,skin,m,xyz

def measure(model,mesh,xyz,steps,tick):
    a,b=gpu(edge_faces(mesh.faces)[:,:2],torch.long).T
    edges0=xyz[:,a]-xyz[:,b]
    delta=torch.zeros_like(xyz,requires_grad=True)
    optimizer=torch.optim.Adam([delta],lr=.047)
    for it in range(steps+1):
        frac=it/steps
        pts=xyz+delta
        grad,score=model.forces(pts.detach(),limit=1.5,fine=2.)
        if it%40==0 or it==steps:
            with torch.no_grad():
                hit=detect(model.k,pts.detach().contiguous(),model.faces)
                distances=delta.norm(dim=2)
                tick([it,round(score.item(),6),len(hit),round(float(distances.mean()),3),round(float(distances.max()),3)])
        if it==steps:break
        diff=delta[:,a]-delta[:,b]
        length=((diff+edges0).norm(dim=2)-edges0.norm(dim=2))
        accel=delta.roll(1,0)+delta.roll(-1,0)-2*delta
        smooth=.005*length.square().sum()+.003*diff.square().sum()+.002*accel.square().sum()+.001*delta.square().sum()
        optimizer.param_groups[0]["lr"]=.047*(.03+.97*(1-frac)**1.5)
        optimizer.zero_grad(set_to_none=True)
        torch.autograd.backward((pts,smooth),(grad,torch.ones_like(smooth)))
        optimizer.step()
    with torch.no_grad():
        flat=delta.reshape(len(delta),-1)
        u=torch.linalg.eigh(flat@flat.T).eigenvectors
        for rank in [1,4,8,12,16,24]:
            if rank>=len(u):break
            axes=u[:,-rank:]
            approx=xyz+(axes@(axes.T@flat)).reshape(xyz.shape)
            tick([rank,model.forces(approx,limit=1.5,fine=1.)[1].item()])
        return delta.detach()

if __name__=="__main__":
    device=os.environ.get("CUDA_VISIBLE_DEVICES")
    throttle(2)
    if device is None:os.environ.pop("CUDA_VISIBLE_DEVICES",None)
    else:os.environ["CUDA_VISIBLE_DEVICES"]=device
    torch.set_num_threads(1)
    t=time.monotonic()
    def tick(item):print(round(time.monotonic()-t,1),item,flush=True)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--parent",required=True)
    parser.add_argument("--steps",type=int,default=180)
    args=parser.parse_args()
    if args.steps<=0:parser.error("--steps must be positive")
    model,skin,m,xyz=setup(args.parent,args.name)
    measure(model,m,xyz,args.steps,tick)