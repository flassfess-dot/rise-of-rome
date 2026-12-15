"""Split the animated source at the cabin and assemble the rigid carriage around the occupant."""
from dataclasses import replace

import numpy as np
import trimesh

from refine_cabin import assembled,describe,upper,standing,high_upper,high_standing
from refine_opening_field import solid,backend
from refine_opening_skin import patch
from refine_woodwork import CARTS,chassis,furnishings,personal_curve


def draft(mesh,name,tick=print):
    n=len(mesh.faces)
    base=solid(mesh.vertices,mesh.faces)
    parts=list(base.decompose())
    host=max(parts,key=lambda p:p.bounding_box()[5])
    pieces=[p for p in parts if p is not host]
    if name=="chariot_archer":
        cube=trimesh.creation.box(extents=[83.4,79,67.6])
        cube.apply_translation([-61.5,16.3,184.2])
        extension=solid(cube.vertices,cube.faces,n)
        driver=(host^(upper(n)+extension))+standing(n)
    else:
        from refine_cabin import at_rail
        driver=(host^high_upper(n,name))+high_standing(n,name)+at_rail(n,name)
    actors=sorted(driver.decompose(),key=lambda p:-p.volume())
    for shard in actors[1:]:
        tick(("other occupant",describe(shard)))
        if shard.volume()>75.:raise ValueError("Incomplete personal object")
    driver=actors[0]
    tick(("person",describe(driver)))
    if name!="scythed_chariot":
        from refine_cabin import loft
        # The forward horse is cut at the back of the harness.
        border=[(-35.,8.),(45.,-4.),(70.,-7.),(91.,-11.),(106.,-21.),
                (122.,-36.),(139.,-48.),(157.,-58.),(245.,-58.)]
        if name=="chariot":border=[(-35.,4.),(58.,4.),(83.,1.),(107.,-4.),(127.,-8.),(151.,-20.),(245.,-60.)]
        forward=loft([(h,0.,end-160.,132.,160.) for h,end in border],n,24,.25)
        horse=sorted((host^forward).decompose(),key=lambda p:-p.volume())
        tick(("horse",describe(horse[0]),[describe(q) for q in horse[1:3]]))
        pieces.append(horse[0])
        if name=="chariot_archer":
            tip,=[p for p in horse[1:] if p.bounding_box()[0]>47. and p.bounding_box()[3]>78.]
            driver=driver+personal_curve(n)+tip
            if len(driver.decompose())!=1:raise ValueError("Detached outer accessory")
            if driver.bounding_box()[3]<79:raise ValueError("Missing second end")
    if name=="chariot_archer":
        # Both capped rear pieces are replaced by complete supports below.
        pieces=[p for p in pieces if not (p.bounding_box()[2]>140 and p.bounding_box()[1]>90)]
    return [driver]+pieces


def assign(out,rig,name):
    v=out.vertices
    tags=np.empty(len(v),dtype="<U20")
    wheel=[rig.names.index(k) for k in ("Wheel.R","Wheel.L")]
    for ids in trimesh.graph.connected_components(out.edges_unique,nodes=np.arange(len(v))):
        x,y,z=v[ids].T
        if z.max()>205 and z.min()<59:label="Driver"
        elif ((rig.ids[ids]==wheel[0])*rig.weights[ids]).sum(1).min()>.9999:label="Wheel.R"
        elif ((rig.ids[ids]==wheel[1])*rig.weights[ids]).sum(1).min()>.9999:label="Wheel.L"
        elif z.min()>90 and y.max()<-125:label="Horse"
        elif y.min()<-140 and z.min()<15:
            label=("Horse.R" if x.mean()<0 else "Horse.L") if name=="scythed_chariot" else "Horse"
        elif y.min()<-130 and z.min()>80:label="Drawbar"
        elif z.max()<75 and (x.min()>68 or x.max()<-68):label="Hubs"
        else:raise ValueError(f"Unmatched part {v[ids].min(0)}, {v[ids].max(0)}")
        tags[ids]=label
    inside=tags=="Driver"
    if not inside.any() or not (tags=="Wheel.R").any() or not (tags=="Wheel.L").any():
        raise ValueError("Missing element")
    if name=="chariot_archer" and (v[inside,0].min()>-89. or v[inside,0].max()<79.):
        raise ValueError("Check both ends of held object")
    return tags


def prepare(mesh,skin,shape,name,tick=print):
    from refine_cabin import anchor_local,round_hem
    from refine_frame import support
    pieces=draft(mesh,name,tick)
    block=backend().Manifold.compose(pieces)
    m=block.to_mesh64()
    data=patch(mesh,skin,shape,np.array(m.vert_properties[:,:3]),np.array(m.tri_verts,dtype=np.int64),
             np.array(m.face_id,dtype=np.int64),dict(edge=.195,width=.067))
    out,rig,delta,index,used=assembled(mesh,skin,data)
    tags=assign(out,rig,name)
    inside=tags=="Driver"
    tick(("split",dict(zip(*np.unique(tags,return_counts=True))),out.area_faces.min()))
    if name=="chariot_archer":
        v=out.vertices.copy()
        stance=np.clip((119.-v[inside,2])/48.,0.,1.)
        v[inside,1]+=stance*(9.+.18*(v[inside,0]+5.))
        out.vertices=v
    out=round_hem(out,inside)
    rig,j=support(rig)
    border=135. if name!="chariot_archer" else 144.
    rig,delta,_=anchor_local(out,rig,delta,inside,np.zeros(len(tags),bool),np.empty(0,int),j,border,26.)
    if name=="chariot_archer":
        # Fade inherited torso and harness offsets on the newly closed edges. The joint motion stays unchanged.
        x,y,z=out.vertices.T
        rear=np.clip((-y-22.)/32.,0.,1.)
        fade=np.where(tags=="Horse",np.maximum(rear,np.clip((51.-z)/24.,0.,1.)),1.)
        fade[inside]*=np.clip((z[inside]-152.)/19.,0.,1.)
        delta*=fade[None,:,None]
    else:
        z=out.vertices[inside,2]
        delta[:,inside]*=np.clip((z-148.)/14.,0.,1.)[None,:,None]
    parts=chassis(name)+furnishings(name)
    body=trimesh.util.concatenate([out]+[m for k,m in parts])
    if not body.is_volume or body.area_faces.min()<1.e-6:raise ValueError("Bad coachwork")
    n=len(body.vertices)-len(out.vertices)
    tags=np.concatenate([tags]+[np.full(len(m.vertices),k) for k,m in parts])
    ids=np.zeros((n,4),int)
    ids[:,0]=j
    wt=np.zeros((n,4))
    wt[:,0]=1.
    final=replace(rig,ids=np.vstack([rig.ids,ids]),weights=np.vstack([rig.weights,wt]))
    controls=np.pad(delta,((0,0),(0,n),(0,0)))
    mapping=np.concatenate([used,np.arange(n)+max(len(mesh.vertices),used.max()+1)])
    z=body.vertices[:,2]
    floor=(tags=="Deck")&(np.abs(z-CARTS[name].z)<.001)
    sole=(tags=="Driver")&(np.abs(z-CARTS[name].z-.18)<.001)
    if not (sole.sum()==40 and floor.sum()>=32):raise ValueError("Invalid stance")
    return body,final,controls,index,mapping,tags,floor,sole,j