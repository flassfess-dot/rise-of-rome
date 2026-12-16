"""Fit the projecting ends of two high-sided carts with the deck kept horizontal."""
import numpy as np
from scipy.spatial import ConvexHull

from refine_joinery import check_metric
from refine_woodwork import CARTS


# Behind the axle, scale the excess length of deck and timbers independently.
# Last two columns are the rise at the lower end of each timber (per six
# registered pixels of thickness), and the setback of the bottom bevel.
FIT={"chariot":(.27,.48,1.5,1.),"scythed_chariot":(0.,.312,0.,0.)}
START=81.


def reshape(v,tags,name):
    short,under,rise,bevel=FIT[name]
    c=CARTS[name]
    y,z=v[:,1:].T
    rear=y>START
    deck=rear&(tags=="Deck")
    frame=rear&(tags=="Frame")
    if (frame.sum()!=8 or not np.allclose(y[frame],c.end-1.) or
            not deck.any() or not np.isclose(y[deck].max(),c.end)):
        raise ValueError("Check deck outline and both rear timber ends")
    q=v.copy()
    q[frame,1]-=(y[frame]-START)*under
    q[frame,2]+=np.maximum(c.z-3.15-z[frame],0.)*(rise/6.)
    q[deck,1]-=(y[deck]-START)*short
    q[deck,1]-=bevel*((c.z-z[deck])/3.)**2*(y[deck]-START)/(c.end-START)
    return q


def clearance(q,tags,sole,name):
    # The upper and lower planar faces are convex, with one fan centre each.
    c=CARTS[name]
    deck=tags=="Deck"
    beams=(tags=="Frame")&(q[:,1]>START)&(abs(q[:,2]-c.z+3.15)<1.e-5)
    if beams.sum()!=4 or sole.sum()!=40:raise ValueError("Check timber seats and soles")
    gaps=[]
    for z,mask in ((c.z,sole),(c.z-3.,beams)):
        surface=q[deck&(abs(q[:,2]-z)<1.e-5),:2]
        if len(surface)!=72:raise ValueError("Non-planar platform")
        hull=ConvexHull(surface)
        if len(hull.vertices)!=71:raise ValueError("Check platform corners")
        margin=-(q[mask,:2]@hull.equations[:,:2].T+hull.equations[:,2]).max()
        if margin<1.:raise ValueError("Insufficient support on platform")
        gaps.append(float(margin))
    return dict(sole_margin_px=gaps[0],timber_margin_px=gaps[1])


def apply(source,body,rig,shape,points,tags,sole):
    from night_worker import sha
    from refine_suite import verified
    from refine_fit import Skin
    from refine_legs import skin_points
    if source.name not in FIT or not verified(source):
        raise ValueError("Check the standing driver on the high-sided cart")
    other=Skin.load(source/"skin.npz")
    with np.load(source/"standing.npz") as parts,np.load(source/"correction.npz") as raw, \
            np.load(source/"surface.npz") as surf:
        checks=[(body.vertices,raw["base"]),(body.faces,surf["f"]),(points,raw["points"]),
                (tags,parts["roles"]),(sole,parts["sole"]),(shape,raw["shape"])]
        checks.extend((getattr(other,k),val) for k,val in vars(rig).items())
        if any(not np.array_equal(a,b) for a,b in checks):
            raise ValueError("Different assembly before fitting the platform")
    pos=reshape(body.vertices,tags,source.name)
    margins=clearance(pos,tags,sole,source.name)
    model=body.copy()
    model.vertices=pos
    if not model.is_volume or model.area_faces.min()<1.e-7:raise ValueError("Invalid platform")
    metric=check_metric(body.vertices,pos,body.faces)
    moved=np.any(pos!=body.vertices,axis=1)
    if (not moved.any() or not set(tags[moved])<={"Deck","Frame"} or np.any(shape[:,moved])
            or not np.all(rig.ids[moved,0]==rig.names.index("Detail.Frame"))
            or not np.all(rig.weights[moved,0]==1.)):
        raise ValueError("Unexpected moving surface")
    actual=points.copy()
    actual[:,moved]=skin_points(pos[moved],rig.ids[moved],rig.weights[moved],rig.joints,rig.world,rig.pos)
    counts={t:int((moved&(tags==t)).sum()) for t in ("Deck","Frame")}
    info=dict(source=sha(source/"walk.glb"),version=source.parent.name,rest=metric,changed=counts,**margins)
    return model,actual,info


def export(source,base,parent,body,skin,shape,scale):
    import json
    from refine_opening_uv import write
    from rig_gltf import read_mesh
    size=write(source/"walk.glb",base,parent,body,skin,shape,np.arange(len(body.vertices)),
               np.arange(len(parent.faces)),scale,extent=0)
    meta=json.loads((source/"corrective.json").read_bytes())
    tex=read_mesh(source/"walk.glb")[-1]
    if len(tex)!=size:raise ValueError("Changed platform atlas")
    return tex,meta["standing"]["tile"],meta["texture"]