"""Repair tiny self-intersecting, singly bounded patches on a moving surface."""
from dataclasses import replace
import numpy as np
import torch
import trimesh

from refine_contact import detect
from refine_contours import gpu
from refine_fair import Replay


def boundary(region):
    """Oriented boundary of a disk or a disk with one collapsed handle."""
    edges=np.vstack([region[:,[0,1]],region[:,[1,2]],region[:,[2,0]]])
    e,ids,c=np.unique(np.sort(edges,axis=1),axis=0,return_index=True,return_counts=True)
    wall=edges[ids[c==1]]
    chi=len(np.unique(region))+len(region)-len(e)
    if np.any(c>2) or not len(wall):return None
    ids,counts=np.unique(wall[:,0],return_counts=True)
    if max(counts)>1:return None
    walk=dict(wall)
    loop=[wall[0,0]]
    while loop[-1] in walk:
        loop.append(walk.pop(loop[-1]))
    if walk or loop[0]!=loop[-1]:return None
    return np.array(loop[:-1]),chi


def minimal_disk(vertices,loop,blocked,forbidden=()):
    """Minimum-area triangulation with a bias against skinny facets and folds."""
    x=vertices[loop]
    v=x-x.mean(0)
    normal=np.cross(v,np.roll(v,-1,axis=0)).sum(0)
    norm=np.linalg.norm(normal)
    if norm<.1:return None
    normal/=norm
    n=len(x)
    cost=np.full((n,n),np.inf)
    path={}
    for i in range(n-1):
        cost[i,i+1]=0.
        path[i,i+1]=[]
    for gap in range(2,n):
        for a in range(n-gap):
            b=a+gap
            if gap+1<n and tuple(sorted((loop[a],loop[b]))) in blocked:continue
            for c in range(a+1,b):
                if tuple(sorted((loop[a],loop[c],loop[b]))) in forbidden:continue
                prior=cost[a,c]+cost[c,b]
                if not np.isfinite(prior):continue
                sides=np.array([v[c]-v[a],v[b]-v[c],v[a]-v[b]])
                cross=np.cross(sides[0],sides[1])
                area=np.linalg.norm(cross)
                if area<.01 or cross@normal<-.93*area:continue
                quality=(sides*sides).sum()/area
                if quality>35:continue
                energy=prior+area+.045*quality+.25*max(0.,-cross@normal)
                if energy<cost[a,b]:
                    cost[a,b]=energy
                    path[a,b]=path[a,c]+path[c,b]+[[loop[a],loop[c],loop[b]]]
    if (0,n-1) not in path:return None
    return np.asarray(path[0,n-1])


def neighborhoods(mesh,left,right):
    adj=mesh.vertex_neighbors
    seeds=set()
    for x in left:
        for y in right:
            if y not in adj[x]:continue
            seeds.add((x,y))
            for z in set(adj[x])&set(adj[y]):
                seeds.add((x,y,z))
    for base in sorted(seeds):
        group=np.unique(base)
        for level in range(3):
            selected=np.isin(mesh.faces,group).any(1)
            region=mesh.faces[selected]
            edges=np.vstack([region[:,[0,1]],region[:,[1,2]],region[:,[2,0]]])
            _,idx,counts=np.unique(np.sort(edges,axis=1),axis=0,return_index=True,return_counts=True)
            wall=edges[idx[counts==1]]
            ids,c=np.unique(wall[:,0],return_counts=True)
            if np.any(c>1):
                group=np.unique(np.r_[group,ids[c>1]])
                continue
            yield group,selected,region
            break


def propose(mesh,left,right,collisions):
    used=set()
    for group,selected,region in neighborhoods(mesh,left,right):
        key=tuple(group)
        if key in used:continue
        used.add(key)
        bound=boundary(region)
        if bound is None:continue
        loop,chi=bound
        if chi not in (-1,1) or len(loop)>19 or len(loop)<3:continue
        if np.linalg.norm(np.ptp(mesh.vertices[loop],axis=0))>18.:continue
        if np.linalg.norm(np.ptp(mesh.vertices[group],axis=0))>7.:continue
        # Reject any diagonal that is still in the surrounding triangulation.
        outside=mesh.faces[~selected]
        near=outside[np.isin(outside,loop).sum(1)>=2]
        existing=set(tuple(sorted((a,b))) for face in near for a,b in zip(face,np.roll(face,1)))
        forbidden=set()
        disk=None
        for _ in range(8):
            test=minimal_disk(mesh.vertices,loop,existing,forbidden)
            if test is None:break
            hits=collisions(np.vstack((outside,test)))
            bad=hits[:,1:]-len(outside)
            bad=bad[(bad>=0).any(1)]
            if not len(bad):
                disk=test
                break
            # A triangle that cuts an existing face is invalid regardless of
            # the other diagonals. Re-solve the polygon without that choice.
            single=bad[(bad<0).any(1)]
            if not len(single):single=bad
            for key in np.unique(single[single>=0]):
                forbidden.add(tuple(sorted(test[key])))
        if disk is None:continue
        # Check the distance to the replacement in both directions. Keep a tight
        # limit on geometric change even for patches hidden from most cameras.
        old=mesh.vertices[region]
        new=mesh.vertices[disk]
        def error(tris,pts):
            nearest=trimesh.triangles.closest_point(np.repeat(tris,len(pts),axis=0),np.tile(pts,(len(tris),1)))
            return np.linalg.norm(nearest.reshape(len(tris),-1,3)-pts,axis=2).min(0).max()
        delta=max(error(new,np.vstack([mesh.vertices[group],old.mean(1)])),error(old,new.mean(1)))
        if delta>2.:continue
        yield float(delta),selected,disk,chi


def compact(mesh,skin,faces):
    ids,inv=np.unique(faces.ravel(),return_inverse=True)
    trial=trimesh.Trimesh(mesh.vertices[ids],inv.reshape(-1,3),process=False)
    if (not trial.is_volume or trial.body_count!=mesh.body_count or
        abs(trial.volume/mesh.volume-1)>.0005):return None
    return trial,replace(skin,weights=skin.weights[ids],ids=skin.ids[ids])


def mend(mesh,skin,tick,passes=4):
    if any(n.startswith(("Wheel.","Basket","Detail.")) for n in skin.names):
        raise ValueError("Check protected components separately")
    history=[]
    for _ in range(passes):
        rep=Replay(mesh,skin)
        xyz=torch.cat([rep.base,gpu(mesh.vertices)[None]])
        def collisions(f):return detect(rep.k,xyz,gpu(f,torch.int32)).cpu().numpy()
        pairs=collisions(mesh.faces)
        if not len(pairs):break
        uniq,count=np.unique(np.sort(pairs[:,1:],axis=1),axis=0,return_counts=True)
        changed=False
        for index in np.argsort(-count)[:12]:
            a,b=uniq[index]
            proposals=list(propose(mesh,mesh.faces[a],mesh.faces[b],collisions))
            for delta,removed,disk,chi in sorted(proposals,key=lambda x:x[0]):
                faces=np.vstack([mesh.faces[~removed],disk])
                # No collision is allowed on the replacement triangles in any pose.
                hits=collisions(faces)
                if len(hits)>=len(pairs) or np.any(hits[:,1:]>=len(faces)-len(disk)):continue
                if (hits[:,0]==len(xyz)-1).sum()>(pairs[:,0]==len(xyz)-1).sum():continue
                result=compact(mesh,skin,faces)
                if not result:continue
                trial,rig=result
                if trial.euler_number!=mesh.euler_number+(1-chi):continue
                info=dict(before=len(pairs),after=len(hits),distance_px=delta,chi=int(chi),
                          triangles_removed=int(removed.sum()),triangles_added=len(disk))
                history.append(info)
                tick(("repair",info))
                mesh,skin=trial,rig
                changed=True
                break
            if changed:break
        if not changed:break
    return mesh,skin,history


def compare_masks(seq,angle,original,updated):
    """Report changed pixels on the actual source grid, including interior background."""
    from scipy.ndimage import binary_fill_holes
    from refine_contours import Kernels
    k=Kernels()
    o=seq.orbit
    s=o.canvas_size
    cams=gpu(np.stack([np.column_stack([o.basis(d,angle),[*o.anchor,0]]) for d in range(32)]))
    states=[]
    for mesh,skin in (original,updated):
        states.append((gpu(skin.points(mesh.vertices)),gpu(mesh.faces,torch.int32)))
    def mask(xyz,faces):
        n=len(xyz)
        proj=torch.empty((1,32,n,3),device="cuda")
        z=torch.zeros((32,s,s),device="cuda",dtype=torch.int32)
        k.call("project",n,32,1,xyz,cams,proj,n)
        k.call("depth",len(faces),32,1,proj,faces,z,n,len(faces),s)
        return (z!=0).cpu().numpy()
    rows=[]
    for p in range(seq.period):
        old,new=[mask(xyz[p],faces) for xyz,faces in states]
        different=old!=new
        if not different.any():continue
        ref=seq.masks(p)>127
        for d in np.flatnonzero(different.any((1,2))):
            add=different[d]&new[d]
            lost=different[d]&old[d]
            r=ref[d]
            rows.append(dict(direction=int(d),phase=p,foreground_added=int((add&r).sum()),
                            foreground_lost=int((lost&r).sum()),background_added=int((add&~r).sum()),
                            background_removed=int((lost&~r).sum()),
                            filled_openings=int((add&~r&binary_fill_holes(r)).sum())))
    counts={key:sum(row[key] for row in rows) for key in ("foreground_added","foreground_lost",
                "background_added","background_removed","filled_openings")}
    return dict(counts=counts,changed=rows,frames=seq.period*32)