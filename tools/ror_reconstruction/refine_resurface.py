"""Refit the surrounding surface of a tiny detached shell that passes through a limb."""
import numpy as np
import torch

from refine_contact import detect
from refine_contours import Kernels,gpu
from refine_islands import subset
from refine_rolling import pieces
from refine_subframe import affine


def shell_support(k,seq,angle,mesh,xyz,s):
    """Measure unique silhouette samples and the actual visible footprint in every camera."""
    o=seq.orbit
    n,size=len(mesh.vertices),o.canvas_size
    main=gpu(mesh.faces[~np.isin(mesh.faces[:,0],s)],torch.int32)
    fragment=gpu(mesh.faces[np.isin(mesh.faces[:,0],s)],torch.int32)
    cams=gpu(np.stack([np.column_stack([o.basis(d,angle),[*o.anchor,0]]) for d in range(32)]))
    projected=torch.empty((1,32,n,3),device=xyz.device)
    depth=torch.zeros((32,size,size),device=xyz.device,dtype=torch.int32)
    patch=torch.zeros_like(depth)
    points=[]
    visible=[]
    positions=[]
    bg=0
    for p,vertices in enumerate(xyz):
        k.call("project",n,32,1,vertices,cams,projected,n)
        depth.zero_()
        patch.zero_()
        k.call("depth",len(main),32,1,projected,main,depth,n,len(main),size)
        k.call("depth",len(fragment),32,1,projected,fragment,patch,n,len(fragment),size)
        ref=gpu(np.stack([np.asarray(seq.frame(d,p).getchannel("A")) for d in range(32)]))>127
        unique=(depth==0)&(patch!=0)
        bg+=int((unique&~ref).sum())
        positions.append(projected[0,:,s,:2].mean(1).round().int().tolist())
        visible.extend([[p,d,x,y] for d,y,x in (patch>depth).nonzero().tolist()])
        for d,y,x in (unique&ref).nonzero().tolist():
            points.append([p,d,x,y,float(patch[d,y,x].view(torch.float32)-2048)])
    return dict(pins=points,positions=positions,visible=visible,background=bg)


@torch.no_grad()
def extract(seq,angle,mesh,skin,tick):
    from refine_rebind import isolated_leaf
    k=Kernels()
    field=affine(skin,16)
    v=gpu(mesh.vertices)
    f=gpu(mesh.faces,torch.int32)
    xyz=((field[...,:3]@v[None,:,:,None])[...,0]+field[...,3]).contiguous()
    del field
    if len(detect(k,v[None].contiguous(),f)):raise ValueError("Rest surface is not clean")
    hits=detect(k,xyz,f)
    if not len(hits):raise ValueError("No crossing")
    ids=mesh.faces[hits[:,1:].cpu().numpy(),0]
    choices=[s for s in pieces(mesh)[1:] if len(s)<=64 and (np.isin(ids,s).sum(1)==1).all()
             and np.linalg.norm(np.ptp(mesh.vertices[s],axis=0))<=8.]
    if len(choices)!=1:raise ValueError("No single crossing fragment")
    s=choices[0]
    joint=isolated_leaf(skin,s)
    data=shell_support(k,seq,angle,mesh,xyz[::16],s)
    n=seq.period*32
    if not (0<len(data["pins"])<=.03*n and len(data["pins"])<=data["background"] and
            len(data["visible"])<=n):raise ValueError("Independent visual detail")
    data.update(vertices=s.tolist(),joint=joint,samples=len(xyz),contacts=len(hits),
                diameter_px=float(np.linalg.norm(np.ptp(mesh.vertices[s],axis=0))))
    tick(("crossing shell",len(s),len(hits),len(data["pins"]),data["background"],len(data["visible"])))
    return *subset(mesh,skin,[s]),data


def signed_distance(tri):
    """Distance from the pixel centre at the origin to each projected triangle."""
    edge=tri.roll(-1,2)-tri
    length=edge.square().sum(-1).clamp_min(1.e-10)
    fraction=(-(tri*edge).sum(-1)/length).clamp(0,1)
    closest=tri+edge*fraction[...,None]
    dist=closest.square().sum(-1).amin(-1).clamp_min(1.e-12).sqrt()
    side=tri[...,0]*edge[...,1]-tri[...,1]*edge[...,0]
    inside=((side>0.).all(-1)|(side<0.).all(-1))
    return torch.where(inside,-dist,dist)


class Anchors:
    def __init__(self,seq,angle,pins):
        o=seq.orbit
        self.t=gpu([p for p,d,x,y,z in pins],torch.long)
        self.goal=gpu([[x-o.anchor[0],y-o.anchor[1]] for p,d,x,y,z in pins])[:,None,None]
        self.view=gpu(np.stack([o.basis(d,angle) for p,d,x,y,z in pins])).transpose(1,2)
        self.depth=gpu([z for p,d,x,y,z in pins])
        self.faces=None

    @torch.no_grad()
    def prepare(self,xyz,faces):
        indices=[]
        for i,p in enumerate(self.t):
            projected=xyz[p]@self.view[i]
            tri=projected[faces.long()]
            distance=signed_distance(tri[None,:,:,:2]-self.goal[i])[0]
            dz=(tri[:,:,2].mean(1)-self.depth[i]).abs()
            order=(distance+.012*dz).topk(32,largest=False).indices
            if distance[order[0]]>1.05:raise ValueError("Fragment has no nearby surface")
            indices.append(faces[order])
        self.faces=torch.stack(indices).long()

    def distance(self,xyz):
        tri=xyz[self.t[:,None,None],self.faces]
        xy=tri@self.view[:,None,:,:2]
        return signed_distance(xy-self.goal).amin(-1)

    def refine(self,mesh,skin,values,maximum,tick):
        """Close residual gaps by projected descent on the existing cyclic controls."""
        from refine_correct import schedule,poses
        field=affine(skin,4)[::4].contiguous()
        v=gpu(mesh.vertices)
        base=(field[...,:3]@v[None,:,:,None])[...,0]+field[...,3]
        weights=gpu(schedule(len(base),len(values)))
        shapes=gpu(values).clone()
        best=None
        for it in range(70):
            shapes.requires_grad_(True)
            distance=self.distance(poses(field,base,weights,shapes))
            score=float(distance.detach().max())
            if best is None or score<best[0]:best=score,shapes.detach().clone()
            if score<-.012:break
            gap=(distance+.021).relu()
            loss=gap.square().sum()
            loss.backward()
            with torch.no_grad():
                step=shapes.grad
                step*=min(2.,.018/max(1e-8,float(step.norm(dim=2).max())))
                shapes-=step
                shapes/=torch.clamp(shapes.norm(dim=2,keepdim=True)/maximum,min=1.)
            shapes=shapes.detach()
        tick(("patch margin",it,-best[0]))
        return best[1].cpu().numpy()

    def loss(self,xyz):
        distance=self.distance(xyz)
        deficit=(distance+.035).relu()
        return (deficit*deficit.clamp_max(.12)).sum()


def footprint(lib,seq,angle,before,after,data):
    """Check all protected pixels on the reloaded GLBs, plus the whole region around them."""
    from night_review import playback,pairs
    from night_worker import sha
    from collections import defaultdict
    pins=defaultdict(list)
    for p,d,x,y,z in data["pins"]:pins[d,p].append((x,y))
    original,changed=playback(before),playback(after)
    if not len(original[0])==len(changed[0])==seq.period:raise ValueError("Missing frames")
    info=dict(vertices=len(data["vertices"]),diameter_px=data["diameter_px"],samples=data["samples"],
              crossings=data["contacts"],joint=data["joint"],visible=len(data["visible"]),
              background=data["background"],protected=len(data["pins"]),lost=[],footprints=seq.period*32,
              source=sha(before),output=sha(after))
    radius=13 if "turn" in data else 6
    info["radius"]=radius
    stats=np.zeros((2,4),dtype=np.int64)
    for d in range(32):
        for p,((src,a),(_,b)) in enumerate(zip(pairs(lib,seq,original,angle,d),pairs(lib,seq,changed,angle,d))):
            src,a,b=map(np.asarray,(src,a,b))
            for x,y in pins[d,p]:
                if min(src[y,x,3],a[y,x,3])<=127:raise ValueError("The reference pixel did not survive reimport")
                if b[y,x,3]<=127:info["lost"].append([p,d,x,y])
            x,y=data["positions"][p][d]
            src,a,b=[m[max(y-radius,0):y+radius+1,max(x-radius,0):x+radius+1] for m in (src,a,b)]
            ref=src[:,:,3]>127
            common=ref&(a[:,:,3]>127)&(b[:,:,3]>127)
            for i,image in enumerate((a,b)):
                mask=image[:,:,3]>127
                rgb=np.abs(src[common,:3].astype(int)-image[common,:3]).sum()
                stats[i]+=[int((mask&ref).sum()),int((mask|ref).sum()),rgb,3*int(common.sum())]
    for label,(tp,union,rgb,channels) in zip(("before","after"),stats.tolist()):
        if not channels or not union:raise ValueError("No visible surface")
        info[label]=dict(iou=tp/union,rgb_mae=rgb/channels,pixels=tp,union=union,common=channels//3)
    return info