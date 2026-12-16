"""Plant both feet on the deck using the registered rear views of the standing figure."""
import numpy as np


def ease(t):
    x=np.clip(t,0.,1.)
    return x*x*(3.-2.*x)


def stance(points,tags):
    from scipy.interpolate import PchipInterpolator
    # Least squares centres at the deck height are (-16.67,59.73) and (4.92,39.68)
    # in D21 through D27. Compensate for the heel-biased position of visible pixels.
    near_x,near_y,far_x,far_y=-17.4,58.6,4.9,37.6
    out=points.copy()
    x,y,z=points.T
    chosen=(tags=="Driver")&(z<114.)&(y>11.)&(np.abs(x+5.)<35.)
    cloth=ease((114.-z)/13.)*ease((z-80.)/14.)*chosen
    twist=-(x+5.)/17.
    # One smooth deformation through the hem and the upper portions of both legs.
    coat=np.column_stack([1.45*twist-1.6,6.4*twist-.45,(-.58-1.1*twist)])
    out+=cloth[:,None]*coat
    for near in (True,False):
        pick=chosen&((x< -5.)==near)&(z<97.2)
        X,Y,Z=points[pick].T
        cx,cy=(-15.8,40.056) if near else (5.8,48.344)
        # Reconstruct the old section axes to remove the inherited shear before turning the boots.
        base=np.array([57.58,58.75,60.7,62.2,64.8,67,70,77,81,87,90,93])
        off=[(0.,0.),(0.,0.),(0.,.1),(0.,1.8),(0.,5.1),(0.,5.8),(0.,5.3),(0.,5.2),(0.,4.2),(.3,.9),(.4,-.2),(.4,-.2)]
        off=np.asarray(off)
        dx=np.interp(Z,base,off[:,0])*(-1. if near else 1.)
        dy=np.interp(Z,base,off[:,1])
        old_y=cy+dy-((9.+.18*(cx+5.))*np.clip((Z-71.)/48.,0.,1.))
        u=X-cx-dx
        w=Y-old_y-.18*(X-cx)*np.clip((119.-Z)/48.,0.,1.)
        angle=np.radians(-38. if near else 13.)*ease((79.-Z)/12.)
        girth=np.interp(Z,[57.,63.,67.,75.,81.,90.,93.],[1.,1.,.98,.86,.87,.96,1.])
        xx=girth*(u*np.cos(angle)-w*np.sin(angle))
        yy=girth*(u*np.sin(angle)+w*np.cos(angle))
        if near:
            control=[[near_x,near_y],[near_x+.2,near_y],[near_x+2.55,near_y+3.45],[-15.1,60.8],
                     [-16.6,56.9],[-18.,54.],[-17.,49.7],[-16.1,46.6],[-15.,44.]]
        else:
            control=[[far_x,far_y],[far_x-.2,far_y],[far_x-.7,far_y+4.4],[4.,40.8],
                     [2.4,38.2],[2.5,35.6],[3.6,32.8],[5.3,32.5],[6.,33.]]
        centers=PchipInterpolator([57.58,60.7,65.,70.,77.,81.,87.,90.,93.],control,axis=0)(Z)
        target=np.column_stack([centers[:,0]+xx,centers[:,1]+yy])
        weight=ease((97.6-Z)/9.)
        out[pick,:2]+=(target-out[pick,:2])*weight[:,None]
        out[pick,2]-=(1.-ease((97.6-Z)/9.))*ease((Z-65.)/25.)*.25
    return out


def bootprints(vertices,sole):
    return [vertices[sole&((vertices[:,0]< -5.)==near)] for near in (True,False)]


ANCHORS={
    "chariot_archer":[[-16.67,59.73,57.58],[4.92,39.68,57.58]],
    "chariot":[[-16.11,85.96,53.58],[1.97,52.,53.58]],
    "scythed_chariot":[[-15.96,87.06,52.98],[1.89,52.94,52.98]],
}


def validate_stance(body,model,tags,sole,name="chariot_archer"):
    """Fitting the cloth must not reverse the tiny triangles where it meets the legs."""
    v=body.vertices
    w=model.vertices
    if not np.array_equal(body.faces,model.faces):raise ValueError("Replaced faces")
    moved=np.any(v!=w,axis=1)
    if (not moved.any() or np.any(tags[moved]!="Driver") or np.any(v[moved,2]>=114.)
            or np.any(~moved[sole]) or not np.array_equal(v[sole,2],w[sole,2])):
        raise ValueError("Unrelated part moved or sole lifted")
    feet=bootprints(w,sole)
    if any(len(part)!=20 for part in feet):raise ValueError("Incorrect footprint")
    anchors=np.stack([part.mean(axis=0) for part in feet])
    if np.max(abs(anchors-ANCHORS[name]))>2.5:
        raise ValueError("Missed the registered boots")
    select=moved[body.faces].any(1)
    cosine=np.sum(body.face_normals[select]*model.face_normals[select],axis=1)
    a,b=body.edges_unique[moved[body.edges_unique].any(1)].T
    ratio=np.linalg.norm(w[a]-w[b],axis=1)/np.linalg.norm(v[a]-v[b],axis=1)
    if not (np.all(cosine>.35) and np.all((ratio>.55)&(ratio<2.)) and model.is_volume):
        raise ValueError("Folded or stretched leg")
    return moved,dict(centres_px=anchors.tolist(),vertices=int(moved.sum()),min_cosine=float(cosine.min()),
                      min_edge_ratio=float(ratio.min()),max_edge_ratio=float(ratio.max()))


def apply(source,body,rig,shape,points,tags,sole,station,scale):
    from night_worker import sha
    from refine_suite import verified
    from refine_fit import Skin
    if source.name not in ANCHORS or not verified(source):raise ValueError("Check pose reference")
    other=Skin.load(source/"skin.npz")
    with np.load(source/"standing.npz") as parts,np.load(source/"correction.npz") as raw, \
            np.load(source/"surface.npz") as surf:
        checks=[(body.vertices,raw["base"]),(body.faces,surf["f"]),(points,raw["points"]),
                (tags,parts["roles"]),(sole,parts["sole"]),(shape,raw["shape"]),(scale,raw["scale"])]
        checks.extend((getattr(other,k),val) for k,val in vars(rig).items())
        if any(not np.array_equal(a,b) for a,b in checks):raise ValueError("Incorrect pre-stance export")
    model=body.copy()
    if source.name=="chariot_archer":
        model.vertices=stance(body.vertices,tags)
    else:
        from refine_crew import crew
        model.vertices=crew(body.vertices,tags,source.name)
    moved,info=validate_stance(body,model,tags,sole,source.name)
    if (np.any(rig.ids[moved,0]!=station) or np.any(rig.weights[moved,0]!=1.)
            or np.any(shape[:,moved]) or np.max(abs(points[:,moved]-body.vertices[moved]))>.001):
        raise ValueError("Unexpected animation at the planted feet or hem")
    actual=points.copy()
    actual[:,moved]+=model.vertices[moved]-body.vertices[moved]
    info.update(source=sha(source/"walk.glb"),version=source.parent.name)
    return model,actual,info