"""Separate a pair of animals at carving time using repeated, translated observations."""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import trimesh

from refine_shape import volume, crop, reduce_closed
from refine_wheels import remove_wheels


def nearest_segment(points,tracks):
    # Approximate the distance to the joint chain with a dense sampling of
    # each segment, including the end of the hoof.
    alpha=np.linspace(0,1,25)
    samples=tracks[:,1:,None,:]*alpha[None,None,:,None]+tracks[:,:-1,None,:]*(1-alpha[None,None,:,None])
    return cKDTree(samples.reshape(-1,3)).query(points)[0]


def classify(pts,chain,margin=0.):
    """Assign horse identities in the common orthographic coordinates."""
    x,y,z=pts.T
    gap=np.abs(x)
    body=(y<12+margin)&(gap>6-margin)&(gap<91+margin)
    # Keep the arm and carried object above the backs, even on an oblique view.
    roof=np.interp(y,[-220,-175,-141,-106,-45,-18,14],[161,161,151,143,142,134,115])
    belly=np.interp(y,[-210,-171,-140,-117,-81,-45,-10,12],[82,61,46,49,49,43,51,75])
    animal=body&(z>=belly-margin)&(z<roof+margin)
    low=(z<74+margin)&(y<42)&(gap>5)
    distances=nearest_segment(pts[low],chain)
    tolerance=np.interp(z[low],[0,20,38,64],[11,10,12,21])
    animal[low]|=distances<tolerance+margin
    # Isolate the drawbar in the visible slot. No connecting slab across the dorsum.
    centre=(gap<4.6+margin)&(y>-176)&(y<37)&(np.abs(z-(96.-y*.095))<6+margin)
    front=np.where(z>128,13.,28.)
    upper=((z>146-margin)&(y>-104))|((y>front-margin)&(z>46-margin))
    deck=(y>32-margin)&(z>32-margin)&(gap<60+margin)
    hubs=(y>23)&(gap>78)&(z>14)
    cart=(centre|upper|deck|hubs)&~animal
    # A moving hind leg is often occluded by the carriage in the bind pose.
    # Do not keep a second copy of it on the lower leading edge of the deck.
    cart&=~((gap<78)&(z<74)&(y<np.interp(z,[30,49,74],[57,53,32])))
    return np.where(animal,np.where(x<0,1,2),np.where(cart,3,0)).astype(np.uint8)


def stencil(raw,origin,step,track):
    indices=np.argwhere(raw)
    points=indices[:,::-1]*step+origin
    labels=classify(points,track)
    x,y,z=points.T
    # Every voxel on the hidden inner side of a horse needs support from
    # the exposed side of the other horse in the same gait phase.
    torso=(labels>0)&(labels<3)&(z>65)&(np.abs(x)<48)
    shifted=indices[torso].copy()
    shifted[:,2]-=np.sign(x[torso]).astype(int)*round(96./step)
    inside=((shifted>=0)&(shifted<raw.shape)).all(1)
    support=np.zeros(len(shifted),dtype=bool)
    dilated=ndi.maximum_filter(raw,size=3)
    support[inside]=dilated[tuple(shifted[inside].T)]!=0
    labels[np.flatnonzero(torso)[~support]]=0
    labels[remove_wheels("scythed_chariot",points)]=0
    out=np.zeros_like(raw)
    out[tuple(indices.T)]=labels
    return out


def shell(field,origin,step,budget,horse):
    from skimage.measure import marching_cubes
    field,origin=crop(field,origin,step)
    labels,_=ndi.label(field,structure=ndi.generate_binary_structure(3,2))
    sizes=np.bincount(labels.ravel())
    keep=sizes>=max(sizes[1:]) if horse else sizes>220
    keep[0]=False
    field=ndi.binary_fill_holes(keep[labels])
    field=ndi.binary_closing(field,iterations=2 if horse else 1)
    scalar=ndi.gaussian_filter(field.astype(np.float32),1.03 if horse else .70)
    v,f,_,_=marching_cubes(scalar,.445,allow_degenerate=False)
    m=trimesh.Trimesh(v[:,::-1]*step+origin,f,process=True)
    parts=[q for q in m.split(only_watertight=False,repair=False) if q.volume>20 and len(q.faces)>40]
    if horse:parts=[max(parts,key=lambda p:p.volume)]
    else:
        def structural(q):
            lo,hi=q.bounds
            # Eliminate thin moving fragments inside wheel openings and
            # unsupported islands above the two backs.
            if q.volume<350:return False
            if q.extents[1]>100 or q.extents[2]>100:return True
            return np.min(np.abs(q.vertices[:,0]))>80 and (hi[0]-lo[0])>45
        parts=[q for q in parts if structural(q)]
    m=trimesh.util.concatenate(parts)
    m.fix_normals(multibody=True)
    trimesh.smoothing.filter_taubin(m,lamb=.45,nu=.48,iterations=6)
    if len(m.faces)>budget:m=reduce_closed(m,budget)
    if not m.is_volume:raise ValueError("Invalid closed part")
    return m


def carve_team(lib,seq,clouds,bind,angle,tick):
    from refine_horse import trajectories
    tracks=trajectories(clouds,seq.unit.name)
    step=1.
    raw,origin=volume(lib,seq.orbit,seq.masks(bind),angle,step)
    raw,origin=crop(raw,origin,step)
    groups=stencil(raw,origin,step,tracks[bind])
    parts=[]
    for i,budget in enumerate((9400,9400,13300),1):
        m=shell(groups==i,origin,step,budget,i<=2)
        tick(("shell",i,len(m.faces),m.body_count,m.euler_number,m.bounds.round(1).tolist()))
        if i<=2:
            feet=tracks[bind,4*(i-1):4*i,-1]
            dist=cKDTree(m.vertices).query(feet)[0]
            tick(("feet",dist.round(2).tolist()))
            if dist.max()>13:raise ValueError("Missing hoof in isolated volume")
        parts.append(m)
    targets=[]
    for pts,chain in zip(clouds,tracks):
        valid=(classify(pts,chain,margin=5)>0)&~remove_wheels(seq.unit.name,pts)
        targets.append(pts[valid])
    return parts,targets



def attach_frame(parts,skin):
    """Rigid link for the central beam, with the moving outer pieces on the wheel joints."""
    first=len(parts[0].vertices)+len(parts[1].vertices)
    cart=parts[2]
    assigned=set()
    for comp in trimesh.graph.connected_components(cart.edges,min_len=4):
        points=cart.vertices[comp]
        lo,hi=points.min(0),points.max(0)
        if np.max(abs(points[:,0]))<10 and lo[1]<-110:
            # This bar spans the gap between the animals. It used to follow
            # whichever moving hoof happened to be closest.
            idx=len(skin.names)
            pivot=points.mean(0)
            skin.names.append("Detail.Frame")
            skin.parents.append(0)
            skin.joints=np.vstack([skin.joints,pivot])
            skin.tips=np.vstack([skin.tips,pivot+[0.,10.,0.]])
            skin.world=np.concatenate([skin.world,np.tile(np.eye(3),(len(skin.world),1,1,1))],axis=1)
            skin.pos=np.concatenate([skin.pos,np.tile(pivot,(len(skin.pos),1,1))],axis=1)
        elif np.min(abs(points[:,0]))>80 and hi[0]-lo[0]>45:
            idx=skin.names.index("Wheel.L" if lo[0]>0 else "Wheel.R")
        else:
            continue
        skin.ids[first+comp]=[idx,0,0,0]
        skin.weights[first+comp]=[1.,0.,0.,0.]
        assigned.add(skin.names[idx])
    if assigned!={"Wheel.L","Wheel.R","Detail.Frame"}:
        raise ValueError(f"Incomplete rigid pieces {assigned}")
    # Prevent wheel and horse controls from deforming the deck. Use a smooth
    # transition to the driver above the curved front board.
    for comp in trimesh.graph.connected_components(cart.edges,min_len=4):
        if cart.vertices[comp,2].max()>160:
            fix_platform(skin,first+comp,cart.vertices[comp,2])


def fix_platform(skin,indices,height):
    idx=skin.names.index("Detail.Frame")
    t=np.clip((height-97.)/40,0.,1.)
    t=t*t*(3.-2.*t)
    w=np.column_stack([1.-t,skin.weights[indices]*t[:,None]])
    ids=np.column_stack([np.full(len(t),idx),skin.ids[indices]])
    selected=np.argsort(-w,axis=1)[:,:4]
    w=np.take_along_axis(w,selected,axis=1)
    skin.ids[indices]=np.take_along_axis(ids,selected,axis=1)
    skin.weights[indices]=w/w.sum(axis=1,keepdims=True)


class Clearance:
    def __init__(self,parts):
        self.left=len(parts[0].vertices)
        self.right=self.left+len(parts[1].vertices)
        self.cart=self.right+len(parts[2].vertices)

    def __call__(self,xyz):
        # Both animal surfaces must stay clear of the cart centreline.
        a=xyz[:,:self.left,0]
        b=xyz[:,self.left:self.right,0]
        gap=(a+5.25).relu().square().sum()+(5.25-b).relu().square().sum()
        # Positive outside the swept wheel. Penalise only the part poking
        # through, using the known axis and outer radius in the game frame.
        import torch
        x,y,z=xyz[:,:self.cart].unbind(-1)
        radius=((y-77)**2+(z-45)**2+.0001).sqrt()
        axial=(x.abs()-71).abs()
        half=torch.where(radius<8,10.,4.7)
        conflict=torch.minimum(half-axial,47.6-radius).relu()
        # Keep the rear of the two bodies outside the front of the cart.
        back=xyz[:,:self.right]
        limit=(20+(60-back[:,:,2]).clamp(0,30)*.44)
        cut=(back[:,:,1]-limit).relu()
        return 2*gap+1.9*conflict.square().sum()+.68*cut.square().sum()



def validate_separation(folder,parts,scale):
    """Check all coordinates in the actual serialized animation, after UV splitting."""
    from rig_gltf import read_mesh
    from night_review import playback
    from night_worker import save
    binary=folder/"walk.glb"
    posed,faces,*_=playback(binary)
    rest=read_mesh(binary)[0]/scale
    all_v=np.vstack([q.vertices for q in parts])
    d,idx=cKDTree(all_v).query(rest)
    sizes=[len(q.vertices) for q in parts]
    label=np.repeat([1,2,3],sizes)[idx]
    label[d>.001]=0  # additional independently articulated parts
    if np.any(np.ptp(label[faces],axis=1)!=0):
        raise ValueError("Faces span multiple part identities")
    gaps=[]
    for phase in posed/scale:
        left=phase[label==1,0]
        right=phase[label==2,0]
        if len(left)<sizes[0] or len(right)<sizes[1]:raise ValueError("Missing surface")
        gaps.append(float(right.min()-left.max()))
    if min(gaps)<=0:raise ValueError("The pair did not stay separated")
    result=dict(gap_px=gaps,min_gap_px=min(gaps),minimum_m=min(gaps)*scale,
                horse_vertices=sizes[:2],horse_euler=[int(m.euler_number) for m in parts[:2]],
                connected=[int(m.body_count) for m in parts[:2]])
    save(folder/"separation.json",result)
    return result


if __name__=="__main__":
    from refine_shape import prepare
    from night_worker import throttle
    throttle(2)
    unit,seq,lib,clouds,_,ang,step,prev=prepare("scythed_chariot",print,True)
    carve_team(lib,seq,clouds,0,ang,lambda v:print(v,flush=True))