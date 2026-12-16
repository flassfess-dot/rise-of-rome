"""Independent rigid-motion probe for the driver's upper body."""
import argparse
import json
from scipy.spatial import cKDTree
from scipy import ndimage as ndi
import numpy as np
from night_worker import save,sha,throttle
from night_review import playback
from night_hull import render,native
from refine_action_review import inputs
from refine_asset_diagnose import entries
from refine_action_track import track
from refine_source import ROOT,output_folder
from rig_gltf import read_mesh


def barycentric(xy,q):
    a,b,c=q.transpose(1,0,2)
    u,v=b-a,c-a
    w=xy-a
    def cross(s,t):
        return s[:,0]*t[:,1]-s[:,1]*t[:,0]
    det=cross(u,v)
    if np.min(abs(det))<1e-8:raise ValueError("Degenerate triangle")
    l=cross(w,v)/det
    m=cross(u,w)/det
    return np.column_stack([1-l-m,l,m])


def samples(poses,faces,driver,basis,offset,n):
    # Rasterize the face ID once. Recover each visible point with barycentric
    # coordinates so that its animated trajectory follows the actual material.
    lib=native(ROOT)
    count=len(faces)
    side=1+int(np.ceil(np.sqrt(count)))
    if count>=2**24:raise ValueError("Too many faces")
    code=np.arange(side*side).reshape(side,side)
    lut=((code[:,:,None]>>np.array([0,8,16]))&255).astype(np.uint8)
    uv=np.column_stack([code.ravel()[:count]%side,code.ravel()[:count]//side])/(side-1.)
    uv=np.ascontiguousarray(np.repeat(uv,3,axis=0),np.float32)
    tri=np.arange(count*3,dtype=np.int32).reshape(-1,3)
    hit=np.zeros((32,n,n),bool)
    depth=np.zeros((32,n,n),float)
    visible=[]
    weights=[]
    for d,b in enumerate(basis):
        q=poses[0]@b.T
        q[:,:2]-=offset[d]+.5
        p=render(lib,q[faces].reshape(-1,3),tri,uv,lut,n)
        labels=p[:,:,:3].astype(int)@[1,256,65536]
        if labels.max()>=count:raise ValueError("Bad face index")
        hit[d]=driver[faces[labels,0]]&(p[:,:,3]>127)
        y,x=np.where(hit[d])
        f=faces[labels[y,x]]
        w=barycentric(np.column_stack([x,y]),q[f,:2].astype(np.float32).astype(float))
        if w.min()<-.0005 or w.max()>1.0005:raise ValueError("Pixel outside recorded triangle")
        depth[d,y,x]=(w*q[f,2]).sum(1)
        visible.append(f)
        weights.append(w)
    return hit,depth,np.vstack(visible),np.vstack(weights)


def head_region(name,coords):
    # Approximate head neighbourhoods in registered 3D space. Exclude the
    # shoulders, hands and tall moving attachments from this motion estimate.
    if name=="chariot_archer":
        center=np.array([-3.,31.,198.])
        radii=np.array([16.,18.,15.])
    else:
        center=np.array([-4.,43.,193.])
        radii=np.array([16.,18.,17.])
    return np.sum(((coords-center)/radii)**2,axis=-1)<=1.


def collect(batch,actions,output,name,head=False):
    row=next(r for r in entries(batch)[1] if r[0]==name)
    src=output_folder(row[1],name)
    folder=output_folder(actions,name)
    dest=output_folder(output,name)
    if dest.exists():raise FileExistsError(dest)
    meta,_,clips,basis,offset=inputs(folder)
    info=json.loads((src/"result.json").read_bytes())
    if (row[-1]!=info["files"]["assembly.glb"] or
            any(sha(src/f)!=v for f,v in info["files"].items())):raise ValueError("Check rig")
    with np.load(src/"standing.npz") as parts,np.load(src/"correction.npz") as pack:
        dist,order=cKDTree(pack["base"]).query(read_mesh(src/"walk.glb")[0]/meta["scale"])
        if dist.max()>.0004:raise ValueError("Check welding")
        tags=parts["roles"][order]
    poses,faces,*_=playback(src/"walk.glb")
    poses/=meta["scale"]
    xyz=poses[0]
    driver=tags=="Driver"
    print(name,len(xyz),driver.sum(),xyz[driver].min(0),xyz[driver].max(0),flush=True)
    if np.ptp(driver[faces].astype(int),axis=1).any():raise ValueError("Mixed roles")
    n=clips["walk"].shape[2]
    hit,depth,vertices,bary=samples(poses,faces,driver,basis,offset,n)
    d,y,x=np.where(hit)
    uvz=np.column_stack([np.column_stack([x,y])+offset[d]+.5,depth[d,y,x]])
    coords=(uvz[:,None]@basis[d]).squeeze(1)
    height=np.zeros_like(depth)
    height[d,y,x]=coords[:,2]
    select=hit&(height>120.)&(clips["walk"][:,0,:,:,3]>127)
    if head:
        selected=head_region(name,coords)
        select[d,y,x]&=selected
        pivot=np.median(coords[selected&(d%4!=2)],axis=0)
    else:
        pivot=np.median(coords[coords[:,2]>120.],axis=0)
    regions=ndi.binary_erosion(select,structure=np.ones((1,3,3)))
    sizes=regions.sum((1,2))
    if (sizes>5).sum()<24 or (sizes[2::4]>5).sum()<6:
        raise ValueError("Insufficient landmarks")
    print("first",select.sum(),"stable",regions.sum(),"held",regions[2::4].sum(),"center",pivot,flush=True)
    geom=dict(depth=depth,basis=basis,pivot=pivot,offset=offset)
    dest.mkdir(parents=True,exist_ok=False)
    kept=regions[hit]
    np.savez_compressed(dest/"samples.npz",pivot=pivot,d=d[kept],x=x[kept],y=y[kept],
                        pts=coords[kept],ids=vertices[kept],weights=bary[kept])
    print("ranges",np.round(np.percentile(coords[kept],[2,50,98],axis=0),2),flush=True)
    data=track(geom,clips,select)
    save(dest/"driver.json",dict(region="head" if head else "upper",source=sha(src/"assembly.glb"),body=sha(folder/"body.glb"),samples=sha(dest/"samples.npz"),pivot=pivot.tolist(),actions=data))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("batch")
    parser.add_argument("actions")
    parser.add_argument("output")
    parser.add_argument("names",nargs="+",choices=("chariot_archer","chariot","scythed_chariot"))
    parser.add_argument("--head",action="store_true")
    args=parser.parse_args()
    throttle(1)
    for name in args.names:collect(args.batch,args.actions,args.output,name,args.head)