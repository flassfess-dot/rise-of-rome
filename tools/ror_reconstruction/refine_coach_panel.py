"""Open the archer's woven panel under the inner rail with capped, solid reveals."""
from dataclasses import dataclass
import numpy as np
import trimesh


@dataclass
class Panel:
    v:np.ndarray
    f:np.ndarray
    keep:np.ndarray
    source:np.ndarray
    mix:np.ndarray
    shell:np.ndarray
    reveal:np.ndarray
    strips:list


def windows(v,f,roles,spans,lower=91.,thick=10.,curve=0.):
    idx=np.flatnonzero(roles=="Body").reshape(71,16)
    if np.any(np.diff(idx.ravel())!=1):raise ValueError("Check body layout")
    # Diagonal across each quad runs from the outer corner at the far
    # station to the inner one at the near station. Cut boundary and
    # diagonal edges, preserving the original planar facets and seams.
    keep=np.ones(len(f),bool)
    by_vertices={tuple(sorted(face)):k for k,face in enumerate(f) if roles[face[0]]=="Body"}
    new=[]
    influence=[]
    skins=[]
    from_face=[]
    caps=[]
    strips=[]
    base={}
    def point(a,b,t):
        key=(int(a),int(b),round(float(t),8))
        if key not in base:
            base[key]=len(v)+len(new)
            new.append(v[a]+t*(v[b]-v[a]))
            influence.append((a,b,t))
        return base[key]
    def face(old,*row):
        choice=by_vertices[tuple(sorted(old))]
        keep[choice]=False
        for j in range(1,len(row)-1):
            tri=[row[0],row[j],row[j+1]]
            if not any(all(a==b for a,b in zip(np.roll(f[choice],t),old)) for t in range(3)):
                tri.reverse()
            skins.append(tri)
            from_face.append(choice)
    def seal(u,w,flip):
        # The two sides can have different diagonals. The edge midpoint
        # on each side connects only within this segment.
        start=len(caps)
        if len(u)!=len(w):raise ValueError("Mismatched sides")
        for a,b,c,d in zip(u[:-1],u[1:],w[:-1],w[1:]):
            for tri in [[a,b,d],[a,d,c]]:
                caps.append(tri[::-1] if flip else tri)
        strips.append((start,len(caps)))
    for left,right in spans:
        rows=idx[left:right+1][:,[3,4,12,11]]
        outer=v[rows[:,0]]
        high=v[rows[:,1]]
        bottom=lower+curve*(1.-np.abs(np.arange(left,right+1)-35.)/35.)
        height=high[:,2]-outer[:,2]
        x=np.clip((bottom-outer[:,2])/height,.1,.79)
        y=1.-np.maximum(2.,thick-3.)/height
        y=np.maximum(x+.06,y).clip(None,.965)
        for j,(row,nxt) in enumerate(zip(rows[:-1],rows[1:])):
            boundaries=[]
            for side in (0,1):
                a,b=row[side*2:side*2+2]
                c,d=nxt[side*2:side*2+2]
                def edge(s):
                    t=s[j]
                    z=s[j+1]
                    # Both diagonal orientations cross a linear height field.
                    if side==1:
                        mid=point(c,b,z/(1.-t+z))
                    else:mid=point(a,d,t/(1.-z+t))
                    return [point(a,b,t),mid,point(c,d,z)]
                lo=edge(x)
                hi=edge(y)
                if side==1:
                    face([c,b,a],c,lo[1],lo[0],a)
                    face([c,b,a],hi[1],b,hi[0])
                    face([d,b,c],lo[2],lo[1],c)
                    face([d,b,c],d,b,hi[1],hi[2])
                else:
                    face([d,a,b],d,hi[1],hi[0],b)
                    face([d,a,b],lo[1],a,lo[0])
                    face([c,a,d],c,a,lo[1],lo[2])
                    face([c,a,d],hi[1],d,hi[2])
                # Split the adjacent solid panel too. Otherwise the reveal
                # would terminate on an unsplit edge at both ends.
                def join(a,b,x,y,q):
                    i=by_vertices[tuple(sorted((q,a,b)))]
                    forward=any(all(one==two for one,two in zip(np.roll(f[i],t),(q,a,b))) for t in range(3))
                    keep[i]=False
                    for u,w in ((a,x),(x,y),(y,b)):
                        skins.append([q,u,w] if forward else [q,w,u])
                        from_face.append(i)
                if j==0:join(a,b,lo[0],hi[0],(a if side==0 else b)-16)
                if j==len(rows)-2:join(c,d,lo[-1],hi[-1],(d if side==0 else c)+16)
                boundaries.append((lo,hi))
            (lo,hi),(l,h)=boundaries
            seal(lo,l,False)
            seal(hi,h,True)
            if j==0:seal([lo[0],hi[0]],[l[0],h[0]],True)
            if j==len(rows)-2:seal([lo[-1],hi[-1]],[l[-1],h[-1]],False)
    verts=np.vstack([v,new])
    triangles=np.vstack([f[keep],skins,caps])
    m=trimesh.Trimesh(verts,triangles,process=False)
    if not m.is_volume or m.area_faces.min()<1.e-6:
        raise ValueError(f"Bad aperture {m.is_watertight} {m.is_winding_consistent} {m.volume} {m.area_faces.min()}")
    return Panel(verts,triangles,keep,np.array(from_face),np.array(influence),np.array(skins),np.array(caps),strips)