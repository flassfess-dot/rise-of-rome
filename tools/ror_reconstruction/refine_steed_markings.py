"""Sample the flank markings of the registered cavalry horse onto the transferred triangles."""
import numpy as np
from scipy import ndimage as ndi

from night_hull import render
from night_worker import sha
from refine_action_bundle import checked
from refine_actor_cloth import mapped
from refine_haunch import donor_data
from refine_source import output_folder,discover,ASSETS,PixelCentre


def ramp(value):
    v=np.clip(value,0.,1.)
    return v*v*(3.-2.*v)


def flank(loc):
    x,y,z=loc.T
    # Donor coordinates before the 86 px longitudinal translation.
    # Stay away from cloth, the rider, underside and moving tail.
    return (ramp((np.abs(x)-10.)/10.)*ramp((y-34.)/9.)*
            ramp((84.-y)/10.)*ramp((z-92.)/9.)*ramp((134.-z)/5.))


def markings(lib,actor,bridge,donor,phase=5):
    record=checked(bridge,"result.json")
    checked(donor,"result.json")
    if record["reference"]!=sha(donor/"result.json"):raise ValueError("Check donor")
    seq=PixelCentre(discover(ASSETS)["heavy_cavalry"])
    ids,tri,uv,image=actor
    with np.load(bridge/"bridge.npz") as info:
        front=len(info["a"])
        rear=info["b"]
        bi=info["bi"]
    with np.load(donor/"correction.npz") as pack:positions=pack["points"][phase]
    faces,tex,surf=donor_data(donor)
    part=tri[(ids[tri]>=front).all(1)]
    if not np.array_equal(rear[ids[part]-front],faces[bi]):raise ValueError("Missing or reordered flank triangles")
    size=len(surf)
    offset=uv[part]*(len(image)-1)-tex[bi]*(size-1)
    left,top=np.rint(offset[0,0]).astype(int)
    if abs(offset-[left,top]).max()>.0004:raise ValueError("Missing UV registration")
    corners=faces[bi].ravel()
    local=tex[bi].reshape(-1,2).astype(np.float32)
    tri=np.arange(len(corners),dtype=np.int32).reshape(-1,3)
    pix,loc,dist=mapped(positions[corners],tri,local,size)
    blend=flank(loc)
    row=blend>0.
    src=tuple(p[row] for p in pix)
    dst=(src[0]+top,src[1]+left)
    base=image[dst].astype(float)
    choose=loc[row,0]>0
    detail=np.zeros_like(base)
    chart=np.column_stack([local*(size-1),np.ones(len(local))])
    s=seq.orbit.canvas_size
    # The donor has a shadow from the rider in a pure profile. Poses at
    # three-quarter rear views expose the markings on both sides.
    for d,active in [(20,choose),(28,~choose)]:
        cam=seq.orbit.basis(d,30)
        frame=np.asarray(seq.frame(d,phase))[:,:,:3].astype(float)
        # Keep low frequency shading from the chariot. Use only visible
        # spatial detail, avoiding a second cast shadow or a seam.
        diff=frame-ndi.gaussian_filter(frame,(2.3,2.3,0.))
        high=np.clip(np.rint(128.+1.45*diff),0,255).astype(np.uint8)
        xyz=positions[corners]@cam.T
        where=np.ascontiguousarray((xyz[:,:2]+seq.orbit.anchor)/(s-1),np.float32)
        raw=render(lib,chart,tri,where,high,size)
        _,idx=ndi.distance_transform_edt(raw[:,:,3]==0,return_indices=True)
        col=raw[tuple(idx[:,src[0],src[1]])][:,:3].astype(float)
        detail[active]=(col[active]-128.)/1.45
    value=detail.mean(1,keepdims=True)
    mask=blend[row]*ramp((base[:,0]-base[:,2]+8.)/18.)
    rgb=np.clip(value,-35.,31.)+np.clip(detail-value,-11.,11.)
    if np.count_nonzero(mask>.6)<150:raise ValueError("Check marking coverage")
    return dst,mask[:,None]*rgb,dict(reference=record["reference"],sheet=sha(seq.unit.sheet),
             texels=int(np.count_nonzero(mask)),phase=phase,views=[20,28])