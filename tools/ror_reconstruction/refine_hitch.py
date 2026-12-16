"""Short articulated connections between the cart frame and the existing harness on the horse."""
from dataclasses import replace
import numpy as np
from night_worker import sha
from refine_suite import verified

from refine_legs import skin_points
from refine_woodwork import path


def ends(mesh,tags,name):
    v=mesh.vertices
    xyz=np.array([25.4,42.,49.]) if name=="chariot_archer" else np.array([27.,46.,46.4])
    n=122 if name=="chariot_archer" else 98
    for s in (-1,1):
        ids=np.flatnonzero((tags=="Frame")&(np.linalg.norm(v-xyz*[s,1.,1.],axis=1)<.01))
        if len(ids)!=1:raise ValueError("Cannot locate the base of a shaft")
        start=ids[0]-n+2
        span=np.arange(start,start+n)
        mask=np.isin(mesh.faces,span)
        if start<0 or (tags[span]!="Frame").any() or np.any(mask.any(1)!=mask.all(1)):
            raise ValueError("Crossed the shaft boundary")
        yield s,span


def connect(mesh,sk,points,tags,name):
    if name=="scythed_chariot":return central(mesh,sk,points,tags)
    if name not in ("chariot_archer","chariot") or "Hitch" in tags:
        raise ValueError("Requires the fitted single-horse frame")
    left,right=(41.,-6.57,71.2),(41.,-6.34,71.2)
    if name=="chariot":left=right=(25.6,-8.13,102.)
    radius=2.74
    v=mesh.vertices
    body=mesh.copy()
    rig=replace(sk,ids=sk.ids.copy(),weights=sk.weights.copy())
    roles=tags.copy()
    changed=points.copy()
    station=sk.names.index("Detail.Frame")
    indices=[]
    for s,span in ends(mesh,tags,name):
        x,y,z=left if s==-1 else right
        reference=np.array([s*43.8,-7.7,70.]) if name=="chariot_archer" else np.array([s*24.,-9.,101.6])
        anchor=np.where(tags=="Horse",np.linalg.norm(v-reference,axis=1),np.inf).argmin()
        if np.linalg.norm(v[anchor]-reference)>4.:raise ValueError("No matching coupler")
        c=np.array([[25.4,42.,49.],[33.,39.,48.],[39.,30.,47.],[41.,20.,51.],
                  [42.,14.,57.],[42.,11.,62.6],[42.,7.,66.],
                  [x+.7,3.,z-2.7],[x+.12,y+3.,z-.57],[x,y,z]])
        c[:,0]*=s
        r=[2.74,2.77,2.94,3.8,4.55,4.5,4.,3.77,radius*1.14,radius]
        amounts=[0.,.084,.239,.417,.57,.70,.79,.87,.949,1.]
        if name=="chariot":
            c=v[span[:-2]].reshape(-1,12,3).mean(1)
            c[4:]=np.array([[27.1,22.,76.],[24.8,11.4,97.],[26.,3.,104.],[x,y,z]])*[s,1.,1.]
            amounts=[0.,0.,0.,0.,.1,.42,.76,1.]
            r=[2.74,2.7,2.7,1.96,1.95,1.96,2.14,radius]
        link=path(c,r)
        if not np.array_equal(link.faces,mesh.faces[np.isin(mesh.faces[:,0],span)]-span[0]):
            raise ValueError("Original face order changed")
        body.vertices[span]=link.vertices
        roles[span]="Hitch"
        u=np.r_[np.repeat(amounts,12),0.,1.]
        active=np.argsort(-sk.weights[anchor])
        joints=sk.ids[anchor,active]
        coef=sk.weights[anchor,active]
        rig.ids[span]=[station,*joints[:3]]
        rig.weights[span]=np.column_stack([1.-u,u[:,None]*coef[:3]/coef[:3].sum()])
        tip=span[u==1.]
        rig.ids[tip]=joints
        rig.weights[tip]=coef
        changed[:,span]=skin_points(link.vertices,rig.ids[span],rig.weights[span],sk.joints,sk.world,sk.pos)
        indices.append((span,anchor))
    return body,rig,changed,roles,indices


def fit_mounts(mesh,role):
    """Match the two different silhouettes of the near and far posts."""
    v=mesh.vertices
    body=mesh.copy()
    for s in (-1,1):
        ids=np.flatnonzero((role=="Trim")&(v[:,0]*s>0)&(v[:,1]<50))
        for d,span in zip((-1,1),ids.reshape(2,62),strict=True):
            old=v[span[:-2]].reshape(6,10,3).mean(1)
            if s==-1:
                c=old[0]+np.array([[0,0,0],[.12,.04,.8],[.21,.06,2.1],
                    [.32,.09,3.8],[.39,.14,5.2],[.4,.15,5.8]])
                r=[1.54,1.79,1.51,1.47,1.28,.93]
            else:
                c=np.array([old[0],[43.,9.+d*4.85,146.],[42.2,4.2+d*4.9,156.],
                            [42.1,1.4+d*4.65,165.],[42.65,-.1+d*4.25,175.],
                            [43.,-1.6+d*3.8,191.+d*4.]])
                r=[1.51,1.89,2.2,3.36,3.1,.64]
            item=path(c,r,10)
            if not np.array_equal(item.faces,mesh.faces[np.isin(mesh.faces[:,0],span)]-span[0]):raise ValueError("Check mount")
            body.vertices[span]=item.vertices
    return body


def central(mesh,sk,points,tags):
    v=mesh.vertices
    span=np.arange(len(v)-86,len(v))
    if (tags[span]!="Frame").any() or np.linalg.norm(v[span[-2]]-[0.,44.,46.6])>.01:
        raise ValueError("Missing central pole")
    c=v[span[:-2]].reshape(-1,12,3).mean(1)
    c[4:]=[[0.,0.8,72.],[0.,-11.52,79.],[0.,-16.,91.75]]
    updated=path(c,[2.4,2.4,2.4,2.4,4.2,2.4,2.4])
    if not np.array_equal(updated.faces,mesh.faces[np.isin(mesh.faces[:,0],span)]-span[0]):
        raise ValueError("Central pole topology changed")
    body=mesh.copy()
    body.vertices[span]=updated.vertices
    roles=tags.copy()
    roles[span]="Hitch"
    changed=points.copy()
    changed[:,span]+=updated.vertices-v[span]
    ref=np.array([0.,-18.,94.])
    q=np.where(tags=="Drawbar",np.linalg.norm(v-ref,axis=1),np.inf).argmin()
    if np.linalg.norm(v[q]-ref)>4.:raise ValueError("No matching yoke")
    return body,sk,changed,roles,[(span,q)]


def rebuild(mesh,rig,points,tags,name):
    body,skin,actual,role,links=connect(mesh,rig,points,tags,name)
    if name=="chariot_archer":
        updated=fit_mounts(body,role)
        actual[:,role=="Trim"]+=(updated.vertices-body.vertices)[role=="Trim"]
        body=updated
    if not body.is_volume or body.area_faces.min()<1.e-6:raise ValueError("Check fitted surfaces")
    return body,skin,actual,role,links


def link_stats(body,pts,role,links):
    edges=body.edges_unique
    edges=edges[role[edges[:,0]]=="Hitch"]
    if (role[edges]!="Hitch").any() or not len(edges):raise ValueError("Link not detachable")
    a,b=edges.T
    ratios=np.linalg.norm(pts[:,a]-pts[:,b],axis=2)/np.linalg.norm(body.vertices[a]-body.vertices[b],axis=1)
    if not (.76<ratios.min()<=ratios.max()<1.30):raise ValueError("Overstretched link")
    caps=[np.r_[ids[-14:-2],ids[-1]].tolist() for ids,_ in links]
    return dict(caps=caps,target="Drawbar" if len(links)==1 else "Horse",
                vertices=int((role=="Hitch").sum()),compression=float(ratios.min()),stretch=float(ratios.max()))


def upgrade(source,mesh,rig,shape,points,tags,k,scale):
    import torch
    from refine_contact import detect
    from refine_contours import gpu
    from refine_fit import Skin
    if not verified(source):raise ValueError("Check fitted cart before installing the harness")
    old=Skin.load(source/"skin.npz")
    with np.load(source/"standing.npz") as parts,np.load(source/"correction.npz") as ref:
        if (not np.array_equal(tags,parts["roles"]) or not np.array_equal(mesh.vertices,ref["base"])
                or not np.array_equal(rig.ids,old.ids) or not np.array_equal(rig.weights,old.weights)
                or not np.allclose(points,ref["points"],rtol=0.,atol=.0001)
                or not np.allclose(shape,ref["shape"],rtol=0.,atol=.000001)):
            raise ValueError("Wrong baseline for hitch")
        # A GPU reduction can change the last bit of a corrective. Reuse the
        # exact checked tracks so unrelated objects keep their original motion.
        shape[:]=ref["shape"]
        points=ref["points"]
    body,skin,actual,role,links=rebuild(mesh,rig,points,tags,source.name)
    selected=role=="Hitch"
    if np.any(shape[:,selected]) or np.any(tags[selected]!="Frame"):
        raise ValueError("Unexpected deformation on the hitch")
    faces=gpu(body.faces,torch.int32)
    if len(detect(k,gpu(body.vertices*scale)[None].contiguous(),faces)):
        raise ValueError("Intersections at rest after installing the harness")
    stats=link_stats(body,actual,role,links)
    stats.update(source=sha(source/"walk.glb"),version=source.parent.name)
    return body,skin,actual,role,stats