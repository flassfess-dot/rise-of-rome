"""Robust atlas refinement using visibility in actual posed surfaces, no generated pixels."""
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image
import torch

from night_review import playback
from refine_contours import Kernels,gpu
from rig_gltf import read_glb,save_glb


def sample_indices(total,cap,device):
    return torch.arange(cap,dtype=torch.long,device=device)*total//cap


class TemporalLinks:
    """Track fixed pixel and camera addresses. A gap always breaks the link."""
    def __init__(self):
        self.offset=0
        self.left=[]
        self.right=[]

    def append(self,valid,count):
        if self.offset+count>=2**31:raise ValueError("Too many temporal samples")
        grid=torch.full_like(valid,-1,dtype=torch.int32)
        grid[valid]=torch.arange(self.offset,self.offset+count,dtype=torch.int32,device=valid.device)
        if self.left:
            if grid.shape!=self.first.shape:raise ValueError("Different image dimensions")
            self.right.append(grid[self.last>=0])
            self.left.append(self.last[valid])
        else:
            self.first=grid
            self.left.append(None)
        self.last=grid
        self.offset+=count

    def close(self):
        if len(self.left)<3:raise ValueError("Expected a complete cycle")
        self.left[0]=self.last[self.first>=0]
        self.right.append(self.first[self.last>=0])
        return torch.stack([torch.cat(self.left),torch.cat(self.right)],1)


def samples(seq, angle, binary, rows=12, cap=6_000_000, patches=None,*,temporal=False):
    xyz,faces,uv,rgb,_=playback(binary)
    return projected_samples(seq,angle,xyz,faces,uv,rgb,rows,cap,patches,temporal)


def projected_samples(seq,angle,xyz,faces,uv,rgb,rows,cap,patches=None,temporal=False):
    """Use negative U on occluders to omit them from a separate actor's atlas."""
    if temporal and (rows<seq.period or patches is not None):raise ValueError("Need every unweighted key")
    if temporal:links=temporal if isinstance(temporal,TemporalLinks) else TemporalLinks()
    k=Kernels()
    o=seq.orbit
    pts=gpu(xyz/o.meters_per_pixel)
    f=gpu(faces,torch.int32)
    tex=gpu(uv)
    cam=gpu(np.stack([np.column_stack([o.basis(d,angle),[*o.anchor,0]]) for d in range(32)]))
    n,s=xyz.shape[1],o.canvas_size
    rays=[]
    for p in np.linspace(0,len(xyz)-1,min(len(xyz),rows),dtype=int):
        pix=torch.empty((1,32,n,3),device='cuda')
        depth=torch.zeros((1,32,s,s),device='cuda',dtype=torch.int32)
        coords=torch.full((32,s,s,2),-1.,device='cuda')
        k.call("project",n,32,1,pts[p],cam,pix,n)
        k.call("depth",len(f),32,1,pix,f,depth,n,len(f),s)
        k.call("atlas_coords",len(f),32,1,pix,f,depth,tex,coords,n,len(f),s)
        ref=gpu(np.stack([np.asarray(seq.frame(d,p)) for d in range(32)]))
        valid=(ref[:,:,:,3]>127)&(coords[:,:,:,0]>=0)
        # Reject background samples near disocclusions. Penalise oblique mismatches
        # through a robust colour loss rather than reprojecting new imagery.
        values=torch.cat([coords[valid],ref[valid][:,:3]],dim=1)
        if patches is not None:
            # Give a repaired region comparable influence to the many other
            # views of these texels. Targets are always original game pixels.
            centre=gpu(patches[p],torch.long)
            r=torch.arange(s,device="cuda")
            patch=((r[None,None,:]-centre[:,0,None,None]).abs()<=6)&(
                   (r[None,:,None]-centre[:,1,None,None]).abs()<=6)
            weight=1.+.42*patch[valid].float()
            values=torch.cat([values,weight[:,None]],dim=1)
        if temporal:links.append(valid,len(values))
        rays.append(values)
    rays=torch.cat(rays)
    if not len(rays):raise ValueError("No visible atlas samples")
    if temporal:
        if len(rays)>cap:raise ValueError("Cannot subsample temporal pairs")
        return rays,rgb,links.close()
    if len(rays)>cap:
        # A float32 linspace may round the last index up beyond 2**24.
        rays=rays[sample_indices(len(rays),cap,"cuda")]
    return rays,rgb


def refine(base,rays,passes=10,diffusion=0.,anchor=.12,robust_floor=8.):
    size=len(base)
    tex=gpu(base.copy()).reshape(-1,3)
    original=tex.clone()
    batches=[]
    for part in rays.split(250000):
        pos=(part[:,:2]*(size-1)).clamp(0,size-1)
        lo=pos.floor().long().clamp_max(size-2)
        x,y=(pos-lo).unbind(-1)
        idx=lo[:,1]*size+lo[:,0]
        ids=torch.stack([idx,idx+1,idx+size,idx+size+1],dim=1)
        w=torch.stack([(1-x)*(1-y),x*(1-y),(1-x)*y,x*y],dim=1)
        batches.append((ids,w,part[:,2:5],part[:,5:6] if part.shape[1]==6 else None))
    for it in range(passes+1):
        gradient=torch.zeros_like(tex)
        count=torch.zeros_like(tex)
        total=0
        for ids,w,ref,priority in batches:
            pred=(tex[ids]*w[:,:,None]).sum(1)
            err=ref-pred
            total=total+err.abs().sum()
            # IRLS per colour channel. A small prior protects underobserved texels.
            scale=18. if it<3 else 8.+(robust_floor-8.)*min(1.,(it-3)/max(1.,.65*passes))
            robust=(1+err.square()/scale**2).rsqrt()
            if priority is not None:robust*=priority
            coeff=w[:,:,None]*robust[:,None,:]
            gradient.index_add_(0,ids.flatten(),(err[:,None,:]*coeff).reshape(-1,3))
            count.index_add_(0,ids.flatten(),coeff.reshape(-1,3))
        if it in (0,passes):
            print("Texture training MAE",it,float(total)/(3*len(rays)),flush=True)
        if it==passes:break
        tex.add_(.95*(gradient+anchor*(original-tex))/(count+anchor))
        # Diffuse the colour correction, preserving the original atlas edges.
        # Nearby unobserved texels fill gaps between rays in the UV map.
        delta=(tex-original).T.reshape(1,3,size,size)
        smooth=torch.nn.functional.avg_pool2d(delta,3,1,1,count_include_pad=False)
        prior=(min(1.,.04+2.*(1.-it/max(1,passes))**2) if robust_floor<8. else 1.)
        tex.add_((smooth-delta).reshape(3,-1).T*(.68*prior/(1+count)))
        if diffusion:
            # Diffuse unreliable high-frequency differences across nearby UV samples.
            # A robust penalty permits real material edges to remain discontinuous.
            x=tex.T.reshape(1,3,size,size)
            smooth=torch.nn.functional.avg_pool2d(x,3,1,1,count_include_pad=False)
            deviation=(smooth-x).reshape(3,-1).T
            spatial=(1+deviation.square().mean(1,keepdims=True)/28**2).rsqrt()
            tex.add_(diffusion*prior*deviation*spatial/(1.+.45*count))
        tex.clamp_(0,255)
    return tex.round().byte().cpu().numpy().reshape(size,size,3)


def replace_atlas(source,destination,rgb):
    tree,data=read_glb(source)
    entry,=tree["images"]
    stream=BytesIO()
    Image.fromarray(rgb).save(stream,format="PNG")
    image=stream.getvalue()
    view=tree["bufferViews"][entry["bufferView"]]
    start=view.get("byteOffset",0)
    end=start+((view["byteLength"]+3)//4)*4
    image_pad=image+bytes((-len(image))%4)
    for other in tree["bufferViews"]:
        if other.get("byteOffset",0)>=end:
            other["byteOffset"]+=len(image_pad)-(end-start)
    view["byteLength"]=len(image)
    entry["mimeType"]="image/png"
    save_glb(tree,bytearray(data[:start]+image_pad+data[end:]),destination)


def tune_atlas(seq,angle,src,dst,rows=12,full=False):
    if full:
        rays,base=samples(seq,angle,src,rows=seq.period,cap=12_000_000)
        tex=refine(base,rays,passes=18,diffusion=.18,anchor=.03)
    else:
        rays,base=samples(seq,angle,src,rows)
        tex=refine(base,rays)
    replace_atlas(src,dst,tex)
    before,after=playback(src),playback(dst)
    if any(not np.array_equal(a,b) for a,b in zip(before[:3],after[:3])):
        raise RuntimeError("Unexpected change to animation, topology or UVs")
    return tex


if __name__=="__main__":
    from refine_source import PixelCentre,ASSETS,discover,ROOT
    from night_hull import native
    from night_review import pairs,similarity
    import sys
    units=discover(ASSETS)
    version=sys.argv[1]
    lib=native(ROOT)
    for name in sys.argv[2:]:
        seq=PixelCentre(units[name])
        dest=ROOT/"experiments"/version/name
        src=dest/"walk.glb"
        dst=dest/"paint-test.glb"
        tune_atlas(seq,30,src,dst)
        train=set(np.linspace(0,seq.period-1,12,dtype=int))
        for binary in (src,dst):
            data=playback(binary)
            measures=np.asarray([[(p in train,*similarity(a,b)) for p,(a,b) in enumerate(pairs(lib,seq,data,30,d))]
                                 for d in range(32)])
            print(name,binary.name,"IoU",measures[:,:,1].mean(),"all",measures[:,:,2].mean(),
                  "unseen",measures[:,:,2][measures[:,:,0]==0].mean(),flush=True)
        del seq,data