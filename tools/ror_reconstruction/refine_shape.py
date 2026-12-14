"""Reference surfaces for the second pass. Keep the nightly data read-only."""
import json
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import marching_cubes
import trimesh

from refine_source import Registered, PixelCentre, ROOT
from night_source import discover, ASSETS, OUTPUT
from night_hull import native, ORDER
from night_worker import save, sha


def previous(unit):
    parent = OUTPUT/"runs"/unit.name
    latest = json.loads((parent/"latest.json").read_bytes())
    folder = parent/latest["run"]
    report = json.loads((folder/"report.json").read_bytes())
    if latest["state"]!="ready" or sha(folder/"walk.glb")!=report["hashes"]["walk.glb"]:
        raise RuntimeError("Baseline failed verification")
    return folder,report


def volume(lib, o, masks, degrees, step, misses=2):
    radius = o.volume_max[0]
    bottom = -max(8, step*4)
    nx = 2*int(np.ceil(radius/step))+1
    nz = int(np.ceil((o.volume_max[2]-bottom)/step))+1
    cameras = np.array([np.column_stack((o.basis(d, degrees)[:2], np.array(o.anchor)+.5))
                        for d in ORDER], np.float32)
    field = np.zeros((nz, nx, nx), np.uint8)
    lib.carve(masks[ORDER], cameras, len(ORDER), o.canvas_size, nx, nz, step, bottom, misses, field)
    field[[0,-1]] = 0
    return field,np.array([-(nx//2)*step,-(nx//2)*step,bottom],np.float32)


def crop(field, origin, step):
    bounds = []
    for axis in range(3):
        occupied = np.nonzero(field.any(axis=tuple(a for a in range(3) if a != axis)))[0]
        if not len(occupied):
            raise ValueError("Empty volume")
        bounds.append(slice(max(0,occupied[0]-3),occupied[-1]+4))
    return field[tuple(bounds)], origin+np.array([s.start for s in bounds[::-1]],np.float32)*step


def select_components(field, min_size=9, extent=6):
    labels,n=ndi.label(field,structure=ndi.generate_binary_structure(3,2))
    sizes=np.bincount(labels.ravel())
    keep=sizes>=min_size
    keep[0]=False
    for i,box in enumerate(ndi.find_objects(labels),1):
        if max(s.stop-s.start for s in box)<extent and sizes[i]<4*min_size:
            keep[i]=False
    return keep[labels]


def reference(lib, seq, p, step, degrees):
    raw,origin=volume(lib,seq.orbit,seq.masks(p),degrees,step)
    raw,origin=crop(raw,origin,step)
    binary=select_components(raw)
    surface=binary & ~ndi.binary_erosion(binary)
    pts=np.argwhere(surface)[:,::-1].astype(np.float32)*step+origin
    return pts, int(binary.sum())


def targets(lib, seq, angle, step, cache, tick):
    spec=dict(registration=seq.manifest(),angle=angle,step=step,version=1)
    marker=cache.with_suffix(".json")
    if marker.is_file() and cache.exists() and json.loads(marker.read_bytes())==json.loads(json.dumps(spec)):
        with np.load(cache,allow_pickle=False) as packed:
            return [packed[f"arr_{i}"] for i in range(seq.period)],packed["sizes"]
    clouds,sizes=[],[]
    for p in range(seq.period):
        if not p%10:
            tick(f"Phase {p+1}/{seq.period}")
        cloud,size=reference(lib,seq,p,step,angle)
        clouds.append(cloud)
        sizes.append(size)
    tmp=cache.with_suffix(".build.npz")
    np.savez(tmp,*clouds,sizes=sizes)
    tmp.replace(cache)
    save(marker,spec)
    return clouds,np.asarray(sizes)


def choose_pose(clouds,sizes,biped):
    merit=[]
    for pts in clouds:
        feet=pts[pts[:,2]<np.percentile(pts[:,2],12)]
        spread=np.std(feet[:,1]) if len(feet)>10 else 0
        if biped:
            # Feet should be clear of each other and neither close to toe-off.
            low=pts[(pts[:,2]<23)&(np.abs(pts[:,0])<21)]
            halves=[low[low[:,0]*side>4] for side in (-1,1)]
            if min(map(len,halves))>15:
                centres=[np.median(part[:,1]) for part in halves]
                sep=abs(centres[1]-centres[0])
                gap=max(np.percentile(part[:,2],2) for part in halves)
                spread=50-abs(sep-32)*.65-max(0,gap-2)
            else:
                spread=-100
        merit.append(spread)
    scores=np.array(merit)/max(1,np.percentile(merit,80))-2*abs(sizes/np.median(sizes)-1)
    return int(np.argmax(scores))


def clean_surface(lib, seq, pose, degrees, step, budget=24000, exclude=None):
    raw,origin=volume(lib,seq.orbit,seq.masks(pose),degrees,step)
    raw,origin=crop(raw,origin,step)
    if exclude is not None:
        indices=np.argwhere(raw)
        cut=indices[exclude(indices[:,::-1]*step+origin)]
        raw[tuple(cut.T)]=0
    binary=select_components(raw,min_size=20,extent=8)
    # Smooth the interior, keep thin support where it is visible in many views.
    strong=ndi.gaussian_filter(binary.astype(np.float32),.91)
    weak=ndi.gaussian_filter(binary.astype(np.float32),.54)
    body=ndi.maximum_filter(strong,size=5)
    amount=np.clip((.85-body)*3,0,1)
    scalar=strong+(weak-strong)*amount
    v,f,_,_=marching_cubes(scalar,.443,allow_degenerate=False)
    m=trimesh.Trimesh(v[:,::-1]*step+origin,f,process=True)
    # Retain closed connected parts with enough support. Do not retain internal bubbles.
    parts=[q for q in m.split(only_watertight=False,repair=False)
           if len(q.faces)>40 and q.extents.max()>=5*step and q.volume>0]
    if not parts:
        raise ValueError(f"No usable components, signed volume {m.volume}")
    m=trimesh.util.concatenate(parts)
    m.fix_normals(multibody=True)
    trimesh.smoothing.filter_taubin(m,lamb=.45,nu=.48,iterations=6)
    if len(m.faces)>budget:
        m=reduce_closed(m,budget)
    if not m.is_volume:
        raise ValueError("Nonmanifold bind surface")
    return m

def reduce_closed(mesh, budget):
    import ctypes as ct
    import subprocess
    cpp=Path(__file__).with_name("refine_reduce.cpp")
    dll=ROOT/("reduce-"+sha(cpp)[:12]+".dll")
    if not dll.is_file():
        temp=dll.with_suffix(".build.dll")
        subprocess.run(["g++.exe","-std=c++14","-O3","-shared","-static",str(cpp),"-o",str(temp)],check=True)
        temp.replace(dll)
    simplify=ct.CDLL(str(dll)).simplify
    simplify.argtypes=[np.ctypeslib.ndpointer(np.float64,ndim=2,flags="C_CONTIGUOUS"),
                       np.ctypeslib.ndpointer(np.int32,ndim=2,flags="C_CONTIGUOUS"),
                       ct.c_int,ct.c_int,ct.c_int]
    simplify.restype=ct.c_int
    v=np.array(mesh.vertices,dtype=np.float64,order="C",copy=True)
    f=np.array(mesh.faces,dtype=np.int32,order="C",copy=True)
    if v.shape[1]!=3 or f.shape[1]!=3 or f.min()<0 or f.max()>=len(v) or not mesh.is_volume:
        raise ValueError("Invalid input to reduction")
    left=simplify(v,f,len(v),len(f),budget)
    f=f[f[:,0]>=0]
    reduced=trimesh.Trimesh(v,f,process=False)
    reduced.remove_unreferenced_vertices()
    if left!=len(f) or not reduced.is_volume or reduced.euler_number!=mesh.euler_number:
        raise ValueError("Reduction damaged topology")
    return reduced


def cached_surface(lib, seq, pose, degrees, step, budget=24000):
    cache=ROOT/("surfaces-centred" if isinstance(seq,PixelCentre) else "surfaces")
    cache.mkdir(exist_ok=True)
    spec=dict(registration=seq.manifest(),pose=int(pose),angle=degrees,step=step,budget=budget,
              impl=sha(Path(__file__)),reducer=sha(Path(__file__).with_name("refine_reduce.cpp")))
    model=cache/(seq.unit.name+".npz")
    marker=model.with_suffix(".json")
    if model.exists() and marker.exists() and json.loads(marker.read_bytes())==json.loads(json.dumps(spec)):
        with np.load(model) as arr:
            return trimesh.Trimesh(arr["v"],arr["f"],process=False)
    mesh=clean_surface(lib,seq,pose,degrees,step,budget)
    temp=model.with_suffix(".building.npz")
    np.savez(temp,v=mesh.vertices,f=mesh.faces)
    temp.replace(model)
    save(marker,spec)
    return mesh


def prepare(name,tick,centred=False):
    from night_source import ASSETS,discover
    unit=discover(ASSETS)[name]
    folder,report=previous(unit)
    seq=(PixelCentre if centred else Registered)(unit)
    if seq.manifest()["sha256"] != report["source"][unit.sheet.name]:
        raise RuntimeError("Sheet changed since baseline")
    lib=native(ROOT)
    cache=ROOT/("targets-centred" if centred else "targets")
    cache.mkdir(parents=True,exist_ok=True)
    angle=30
    step=max(.95,report["stats"]["voxel_px"]*.78)
    clouds,sizes=targets(lib,seq,angle,step,cache/(name+".npz"),tick)
    bind=choose_pose(clouds,sizes,unit.group in ("foot","workers"))
    return unit,seq,lib,clouds,bind,angle,step,folder


if __name__=="__main__":
    from night_worker import throttle
    import sys,time
    throttle(2)
    for name in sys.argv[1:]:
        t=time.time()
        def tick(msg):
            print(name,round(time.time()-t,1),msg,flush=True)
        unit,seq,lib,clouds,bind,angle,step,folder=prepare(name,tick)
        tick(("bind",bind,"step",step))
        m=cached_surface(lib,seq,bind,angle,step*.60)
        tick((m.is_volume,len(m.faces),m.body_count,m.volume))
        del seq,clouds