"""An open deck and a separate standing occupant in registered rest coordinates."""
import numpy as np
import trimesh
from dataclasses import replace
from refine_opening_field import solid,backend


def loft(rows,start,sides=28,exponent=1.):
    # Sections are ordered by height. A single shared ring closes every seam.
    q=2*np.pi*np.arange(sides)/sides
    unit=np.column_stack([np.cos(q),np.sin(q)])
    unit=np.sign(unit)*np.abs(unit)**exponent
    layers=[]
    for z,x,y,a,b in rows:
        p=unit*[a,b]+[x,y]
        layers.append(np.column_stack([p,np.full(sides,z)]))
    f=[]
    for j in range(len(rows)-1):
        for i in range(sides):
            a=sides*j+i
            b=sides*j+(i+1)%sides
            f.extend([[a,b,b+sides],[a,b+sides,a+sides]])
    k=(len(rows)-1)*sides
    for i in range(1,sides-1):f.extend([[0,i+1,i],[k,k+i,k+i+1]])
    return solid(np.vstack(layers),f,start)


def well(index):
    return loft([
        (57.4,-5,38,21,19),
        (63,-5,38,22,19.5),
        (74,-5,38,24,20.5),
        (93,-5,38,25,23),
        (112,-6,40,27,28),
        (128,-6,38,31,29),
        (132.5,-6,37,31,28),
        (137,-6,32,34.65,33.5),
        (140,-6,24,35.6,42),
        (146,-6,19,36.4,47),
        (161,-6,18,35,49),
        (175,-6,19,35,48),
        (218,-6,20,36,47)],index,32,.53)


def upper(index):
    return loft([
        (128.4,-6,33,14,13),
        (135,-6,32,17,17),
        (139,-6,32,18,17),
        (143.4,-6,32,19,16.9),
        (146.5,-6,28,21,20.2),
        (149.8,-7,19,24,28.6),
        (153,-7,14,30,34),
        (158,-6,17,31,34),
        (171,-6,20,32,42),
        (216,-6,20,32,42)],index,32,.72)


def standing(index,build=loft):
    # Closed body below the visible blue sash, including the cloth, both legs and feet.
    garment=build([
        (98,-5,40,17,15),(100,-5,40,21,19),
        (107,-5,40,21,20),(114,-6,40,20,19),
        (122,-6,38,19,19),(128,-6,36,18.3,18.8),
        (129.5,-6,36,19.1,19.4),(137.8,-6,33,18.5,19.8),
        (139,-6,33,17.5,18.4),(144,-6,34,14,15),(148,-6,34,10,9)],index,32)
    for i in (-1,1):
        x=-5+(i*10.8)
        y=41+2.2*i
        foot=build([
          (57.58,x,y-5.8,5.25,10.7),(58.75,x,y-5.8,5.75,11.3),
          (60.7,x,y-5.7,5.7,11.3),(62.2,x,y-4.,5.35,9.25),
          (64.8,x,y-.7,4.35,5.35),(67,x,y,4.2,4.8),
          (70,x,y-.5,4.75,5.6),(77,x,y-.6,6.,6.35),
          (81,x,y-1.6,6.45,6.8),(87,x+.3*i,y-4.9,6.1,6.2),
          (90,x+.4*i,y-6,6.6,7.2),(93,x+.4*i,y-6,6.8,7.15),
          (98,x-.7*i,y-5,7.4,8.),(104,x-2*i,y-4,8.5,9.),
          (111,x-3*i,y-3,8.9,9.1),(114,x-3*i,y-3,7.1,7.1)],index,20)
        garment=garment+foot
    return garment


def station(name):
    """Foot centre, deck elevation and front-waist reference in registered sprite pixels."""
    return {"chariot_archer":(-5.,42.,57.4,33.),
            "chariot":(-3.,68.,53.4,51.),
            "scythed_chariot":(-3.,80.,52.8,53.)}[name]


def high_upper(index,name):
    x,y,z,c=station(name)
    return loft([
        (122.,-4,c+5,14,13),
        (128.,-4,c+3,13.4,13.2),
        (132.,-4,c+2,13.8,14.4),
        (135.,-4,c,15.2,15.1),
        (139.,-4,c,16.9,17.4),
        (144.,-4,c,17.8,18.1),
        (149.,-4,c,19.1,19.6),
        (155.,-2,c-1,24.,23.),
        (158.,-2,38,50,117),
        (173.,-2,38,52,119),
        (243.,-2,36,52,119)],index,32,.74)


def at_rail(index,name):
    """The cropped forearm descends to the rim. The fingertips lie on its outer side."""
    team=name=="scythed_chariot"
    x=12. if team else 10.
    y=4. if team else 3.
    h=126. if team else 124.
    arm=loft([
        (h+.6,x,y+1.5,4.2,3.8),(h+2.6,x,y+1.1,5.1,4.2),
        (h+5.4,x,y+2.,5.,4.8),(h+7.5,x,y+4.3,4.4,5.),
        (h+9.2,x+.7,y+6.6,4.4,5.9),
        (h+10.2,x+1.,y+7.5,5.4,6.6),(h+13.5,x+2.,y+11.,6.0,7.3),
        (143.4,x+4.6,21.5,6.6,8.2),(147.6,x+5.,26.5,7.2,8.),
        (151.5,x+4.7,30.,7.1,8.7),(156.,x+3.4,33.9,7.6,9.3),
        (161.,x+.6,38.7,7.2,9.7),(165.,x-2.7,42.6,5.7,8.1),
        (167.,x-6.,44.,4.7,5.)],index,22)
    for i,offset in enumerate([-3.45,-1.15,1.15,3.45]):
        a=x+offset
        b=y-2.3+.14*offset
        start=h-6.+[1.,0.,.6,2.1][i]
        finger=loft([(start,a,b+.2,.55,.55),(start+.83,a,b,1.02,1.07),
            (h-.9,a,b-.26,1.06,1.13),(h+1.5,a,b,1.04,1.14),
            (h+3.5,a,b+1.48,1.,1.22),(h+4.6,a,b+2.75,.88,1.)],index,10)
        arm=arm+finger
    return arm


def high_standing(index,name):
    x,y,z,c=station(name)
    # Transfer the short tunic and the two feet from the common standing proportions.
    # The hips follow the source belt, the shins lean into the stance above the axle.
    shift=y-41.
    team=name=="scythed_chariot"
    def shifted(rows,start,sides):
        revised=[]
        for h,a,b,u,w in rows:
            delta=np.interp(h,[57.58,82,98,106,120,128,138,148],
                           [shift,shift-1,26 if team else 21,25 if team else 20,23 if team else 19,21 if team else 18,18 if team else 17,17])
            if sides==20:
                # The near foot is aft and the other is forward, as seen in the rear view.
                target=(88. if team else 84.) if a< -5. else (62. if team else 54.)
                init=y+(-2.2 if a< -5. else 2.2)
                delta+=(target-init)*np.interp(h,[57.58,72.,87.,97.,108.],[1.,1.,.61,.26,0.])
            height=h+np.interp(h,[57.58,84,98,114,128,140,148],
                                  [z-57.4,z-57.4,-2,-2.5,-2,-2,-1])
            r=np.interp(h,[57.,85.,98.,128.,142.],[2,2,1.3,1.2,.6])
            if h>137.8:u,w=u*.88,w*.86
            revised.append((height,a+r,b+delta,u,w))
        return loft(revised,start,sides)
    return standing(index,shifted)


def describe(s):
    return (s.num_tri(),round(s.volume(),2),np.round(s.bounding_box(),1).tolist())


def partition(mesh,tick=print):
    n=len(mesh.faces)
    base=solid(mesh.vertices,mesh.faces)
    def extension(z):
        cube=trimesh.creation.box(extents=[83.4,79,220-z])
        cube.apply_translation([-61.5,16.3,(220+z)/2.])
        return solid(cube.vertices,cube.faces,n)
    tool=well(n)+extension(150.4)
    upper_cut=upper(n)+extension(152.4)
    lower=standing(n)
    driver=(base^upper_cut)+lower
    hull=base-tool
    if driver.status()!=backend().Error.NoError or hull.status()!=backend().Error.NoError:
        raise ValueError("Invalid solid")
    people=sorted(driver.decompose(),key=lambda m:-m.volume())
    for shard in people[1:]:
        tick(("clipped upper",describe(shard)))
        if shard.volume()>75:raise ValueError("Disconnected body")
    driver=people[0]
    return driver,hull


def assembled(mesh,skin,data):
    ids=data["mapping"].copy()
    fresh=(ids<0)
    ids[fresh]=len(mesh.vertices)+np.arange(int(fresh.sum()))
    if len(np.unique(ids))!=len(ids):raise ValueError("Ambiguous weld")
    index=data["original"]
    order=np.argsort(ids)
    used=ids[order]
    f=np.vstack([mesh.faces[index],ids[data["faces"]]])
    out=trimesh.Trimesh(data["v"][order],np.searchsorted(used,f),process=False)
    if not (out.is_volume and out.nondegenerate_faces().all() and out.unique_faces().all()
            and out.area_faces.min()>1.e-6):
        raise ValueError(f"Bad solid {out.is_volume} {out.area_faces.min()} {out.nondegenerate_faces().all()}")
    rig=replace(skin,weights=data["weights"][order],ids=data["bones"][order])
    return out,rig,data["shape"][:,order],index,used


def layout(mesh,skin,shape,tick=print,name='chariot_archer'):
    from refine_opening_skin import patch
    if name!="chariot_archer":raise ValueError("The original cabin cut is specific to the archer")
    bench=station(name)
    driver,hull=partition(mesh,tick)
    parts=sorted(hull.decompose(),key=lambda m:-m.num_tri())
    other=[]
    for obj in parts:
        z=obj.bounding_box()[2]
        if obj.num_tri()<100 and 80<z<141 and obj.volume()<20.:
            tick(("tiny",describe(obj)))
            continue
        other.append(obj)
    pieces=[driver,*other]
    block=backend().Manifold.compose(pieces)
    m=block.to_mesh64()
    data=patch(mesh,skin,shape,np.array(m.vert_properties[:,:3]),np.array(m.tri_verts,dtype=np.int64),
             np.array(m.face_id,dtype=np.int64),dict(edge=.195,width=.067))
    out,rig,delta,index,used=assembled(mesh,skin,data)
    v=out.vertices.view(np.ndarray)
    # The occupant must be a closed component from the highest head point down to the soles.
    components=trimesh.graph.connected_components(out.edges_unique,nodes=np.arange(len(v)))
    actor,=[ids for ids in components if v[ids,2].max()>205. and v[ids,2].min()<bench[2]+1.]
    inside=np.zeros(len(v),bool)
    inside[actor]=True
    floor=(~inside)&(np.abs(v[:,2]-bench[2])<.001)&(used>=len(mesh.vertices))
    sole=inside&(np.abs(v[:,2]-(bench[2]+.18))<.001)
    if not (sole.sum()>=20 and floor.sum()>=16):raise ValueError("Missing deck")
    center=np.array([bench[0],bench[1],bench[2]+4.6])
    mid=np.array([-6,bench[3],133])
    slide=lambda p:(skin.world@(p-skin.joints)[None,:,:,None])[...,0]+skin.pos-p
    avg=slide(center)
    cost=(np.linalg.norm(avg,axis=-1).max(0)+np.linalg.norm(slide(mid),axis=-1).max(0)
            +40*np.linalg.norm(skin.world-np.eye(3),axis=(2,3)).max(0))
    j=int(np.argmin(cost))
    tick(("station",j,skin.joints[j],cost[j]))
    free=np.flatnonzero(used>=len(mesh.vertices))
    tick(("components",out.body_count,len(out.vertices),len(out.faces),len(actor),len(index),len(free),out.area_faces.min()))
    return out,rig,delta,index,used,inside,floor,sole,j


def anchor_local(out,rig,delta,inside,floor,frozen,j,border,falloff):
    v=out.vertices.view(np.ndarray)
    ratio=np.ones(len(v))
    ratio[inside]=np.clip((v[inside,2]-border)/falloff,0.,1.)
    ratio[~inside]=1.
    ratio[floor]=0.
    ratio[frozen]=1.
    return mix_support(rig,delta,ratio,j)


def mix_support(rig,delta,ratio,j):
    move=np.flatnonzero(ratio<1.)
    dense=np.zeros((len(move),len(rig.names)))
    np.add.at(dense,(np.arange(len(move))[:,None],rig.ids[move]),rig.weights[move]*ratio[move,None])
    dense[:,j]+=1.-ratio[move]
    ids=np.argsort(-dense,axis=1)[:,:4]
    w=np.take_along_axis(dense,ids,1)
    sk=replace(rig,ids=rig.ids.copy(),weights=rig.weights.copy())
    sk.ids[move]=ids
    sk.weights[move]=w/w.sum(axis=1,keepdims=True)
    offsets=delta.copy()
    offsets[:,move]*=ratio[None,move,None]
    return sk,offsets,ratio


def separate_contacts(out,sk,k,protected,scale,tick=print):
    """Align locally introduced seams at every sampled pose before adding corrective shapes."""
    from refine_contact import detect
    from refine_contours import gpu
    from refine_impact import penetration
    from refine_subframe import affine
    import torch
    F=out.faces.view(np.ndarray)
    faces=gpu(F,torch.int32)
    field=affine(sk,16)
    v=gpu(out.vertices)
    q=out.copy()
    changes=[]
    for cycle in range(10):
        xyz=(field[...,:3]@v[None,:,:,None])[...,0]+field[...,3]
        hits=detect(k,xyz.contiguous(),faces).cpu().numpy()
        rest=detect(k,gpu(q.vertices*scale)[None],faces).cpu().numpy()
        hits=np.vstack((hits,rest))
        if not len(hits):
            tick(("clear",cycle,len(changes)))
            return q,changes
        pairs=np.unique(np.sort(hits[:,1:],axis=1),axis=0)
        if len(pairs)>80:raise ValueError("Too many collisions")
        ids=np.unique(F[pairs])
        fixed=np.isin(ids,protected)
        if fixed.all():raise ValueError("Locked surface")
        a=gpu(q.vertices[ids])
        base=gpu(out.vertices[ids])
        linear=field[:,ids].contiguous()
        p=gpu(np.searchsorted(ids,F[pairs]),torch.long)
        x0=(linear[...,:3]@a[None,:,:,None])[...,0]+linear[...,3]
        lin=torch.cat((linear[...,:3],torch.eye(3,device=a.device).expand(1,len(a),3,3)))
        start=torch.cat((x0,a[None]))
        gap=penetration(start,p)
        tick(("target",cycle,len(pairs),len(ids),len(hits),float(gap.min()),float(gap.amax(0).min())))
        delta=torch.zeros_like(a,requires_grad=True)
        opt=torch.optim.Adam([delta],lr=.015)
        for t in range(152):
            positions=start+(lin@delta[None,:,:,None])[...,0]
            gap=penetration(positions,p)
            if float(gap.detach().min())>.011:break
            penalty=(.021-gap).relu().square().sum()+.018*delta.square().sum()
            opt.zero_grad(set_to_none=True)
            penalty.backward()
            opt.step()
            with torch.no_grad():
                delta[fixed]=0.
                d=a+delta-base
                delta[:]=base-a+d*(.69/d.norm(dim=1,keepdim=True).clamp_min(.001)).clamp_max(1.)
        if not t:
            for frame,l,r in hits[:3]:
                tick(("ambiguous",frame,l,r,F[[l,r]],v[F[[l,r]]].cpu().numpy().round(4)))
            raise ValueError("Check interval")
        step=delta.detach().cpu().double().numpy()
        q.vertices[ids]=q.vertices[ids]+step
        v=gpu(q.vertices)
        changes.append(dict(contacts=len(hits),pairs=len(pairs),moved=int(np.sum(~fixed)),
                              step=float(np.linalg.norm(step,axis=1).max())))
        tick(("step",changes[-1],float(gap.min().detach())))
    raise ValueError("Cannot stabilize new faces")


def round_hem(model,inside,amplitude=.18,steps=4):
    # At the knee the cut left several collinear edges on the lower face of the tunic.
    tri=model.edges
    ids=np.flatnonzero(inside&(model.vertices[:,2]>96.)&(model.vertices[:,2]<102.))
    base=model.vertices.view(np.ndarray)
    p=base.copy()
    src,dst=tri[np.isin(tri[:,0],ids)].T
    for _ in range(steps):
        change=np.zeros_like(p)
        np.add.at(change,src,p[dst]-p[src])
        motion=change[ids]/np.bincount(src,minlength=len(p))[ids,None]
        step=p[ids]-base[ids]+.13*motion
        step*=np.minimum(1.,amplitude/np.maximum(np.linalg.norm(step,axis=1,keepdims=True),.0001))
        p[ids]=base[ids]+step
    revised=model.copy()
    revised.vertices=p
    if not revised.is_volume or revised.area_faces.min()<1.e-6:raise ValueError("Invalid tunic")
    return revised