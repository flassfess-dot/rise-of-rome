"""Detect crossing non-neighbour faces and keep a short-term set of separating planes."""
import numpy as np
import torch
from refine_contours import gpu,Kernels


def contact_batches(t,nf,limit=768*1024**2):
    """Bound temporary CUDA memory for dense mesh-time products."""
    if min(t,nf,limit)<1:raise ValueError("Invalid contact grid")
    bins=1<<(nf*2-1).bit_length()
    chunk=max(1,limit//(4*(11*nf+bins)))
    return (slice(i,min(i+chunk,t)) for i in range(0,t,chunk))


@torch.no_grad()
def detect(k,xyz,faces,capacity=350000):
    if not xyz.is_contiguous() or xyz.dtype!=torch.float32 or faces.dtype!=torch.int32:
        raise ValueError("Invalid vertex or index layout")
    rows=[]
    free=capacity
    for part in contact_batches(len(xyz),len(faces)):
        local=detect_block(k,xyz[part],faces,free)
        if not len(local):continue
        local[:,0]+=part.start
        rows.append(local)
        free-=len(local)
    if not rows:return torch.empty((0,3),dtype=torch.long,device=xyz.device)
    return rows[0] if len(rows)==1 else torch.cat(rows)


@torch.no_grad()
def detect_block(k,xyz,faces,capacity):
    t,n,_=xyz.shape
    nf=len(faces)
    bins=1<<(nf*2-1).bit_length()
    head=torch.full((t,bins),-1,dtype=torch.int32,device="cuda")
    nxt=torch.empty((t,nf),dtype=torch.int32,device="cuda")
    box=torch.empty((t,nf,10),device="cuda")
    count=torch.zeros(1,dtype=torch.int32,device="cuda")
    rows=torch.empty((max(1,capacity),3),dtype=torch.int32,device="cuda")
    k.call("index_faces",nf,1,t,xyz,faces,head,nxt,box,n,nf,bins)
    k.call("crossings",nf,1,t,xyz,faces,head,nxt,box,rows,count,n,nf,bins,capacity)
    size=count.item()
    if size>capacity:raise RuntimeError("Too many contacts for the current batch")
    return rows[:size].long()


def normal(tris):
    a,b,c=tris.unbind(1)
    return torch.nn.functional.normalize(torch.linalg.cross(b-a,c-a),dim=-1)


class Contact:
    def __init__(self,model):
        self.k=model.k
        self.faces=model.faces
        self.frames=[]
        self.entries=None
        self.peak=0
        self.total=0

    @torch.no_grad()
    def refresh(self,xyz):
        pairs=detect(self.k,xyz,self.faces)
        if len(pairs):
            count=torch.bincount(pairs[:,0],minlength=len(xyz))
            self.peak=int(count.max().item())
        else:
            self.peak=0
        self.total=len(pairs)
        # Reuse separating planes to prevent immediate re-entry on the next step.
        t,a,b=pairs.T
        nf=len(self.faces)
        code=(t*nf+torch.minimum(a,b))*nf+torch.maximum(a,b)
        self.frames.append(code)
        self.frames=self.frames[-12:]
        keys=torch.unique(torch.cat(self.frames))
        t=keys//(nf*nf)
        u,v=self.faces[keys//nf%nf],self.faces[keys%nf]
        x=xyz[t[:,None],u]
        y=xyz[t[:,None],v]
        # Select a minimum translation direction from both face normals
        # and all nine edge pairs. Never push through an entire neighbouring limb.
        edges=x-x.roll(1,dims=1)
        other=y-y.roll(1,dims=1)
        axes=torch.linalg.cross(edges[:,:,None],other[:,None]).flatten(1,2)
        axes=torch.cat((normal(x)[:,None],normal(y)[:,None],axes),dim=1)
        valid=axes.norm(dim=-1)>.00001
        axes=torch.nn.functional.normalize(axes,dim=-1)
        left=x@axes.transpose(1,2)
        right=y@axes.transpose(1,2)
        pos=left.amin(1)-right.amax(1)
        neg=right.amin(1)-left.amax(1)
        select=torch.maximum(pos,neg).masked_fill(~valid,-1.e6).argmax(1)
        row=torch.arange(len(t),device=t.device)
        sign=torch.where(pos[row,select]>=neg[row,select],1.,-1.)
        dirs=axes[row,select]*sign[:,None]
        self.entries=(t,u,v,dirs)
        return pairs

    def loss(self,xyz):
        if self.entries is None:return 0.
        t,u,v,dirs=self.entries
        x=xyz[t[:,None],u]
        y=xyz[t[:,None],v]
        gap=((x*dirs[:,None]).sum(2).amin(1)-(y*dirs[:,None]).sum(2).amax(1))
        deficit=(.055-gap).relu()
        return (deficit*deficit.clamp_max(.22)).sum()


if __name__=="__main__":
    import sys,json
    from refine_fit import Skin
    from refine_source import ROOT
    k=Kernels()
    for arg in sys.argv[1:]:
        folder=ROOT/"experiments"/arg
        if (folder/"surface.npz").exists():
            mesh=np.load(folder/"surface.npz")
            v=mesh["v"]
        else:
            mesh=np.load(ROOT/"surfaces-centred"/(folder.name+".npz"))
            v=np.load(folder/"rest.npy")
        skin=Skin.load(folder/"skin.npz")
        xyz=gpu(skin.points(v))
        f=gpu(mesh["f"],torch.int32)
        row=detect(k,xyz,f)
        counts=np.bincount(row[:,0].cpu().numpy(),minlength=len(xyz))
        ref=json.loads((folder/"geometry.json").read_bytes())
        check=np.asarray(ref["crossing_pairs"])[::ref["substeps"]]
        print(arg,"CUDA",counts,"Blender",check,"peak",counts.max(),flush=True)