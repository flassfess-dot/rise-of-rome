"""Recheck the pilot-specific defects on animated vertices, including pre-skin morphs."""
import argparse
from pathlib import Path
import numpy as np
import trimesh
from night_review import playback
from refine_pilot_mesh import load,unpack,SCALE,PILOTS
from refine_action_bundle import checked
from night_worker import save,sha
from refine_source import output_folder
from audit_arm_clearance import arm_loop,loop_gap,sections
from fit_drape import profiles,cloth

CLOUD=Path(__file__).resolve().parents[2]/".tools/ror_reconstruction/rig-observations/surfaces.npz"


def fabric(sk,tri,f,uv,image):
    xy=(uv[f].mean(axis=1)*image.shape[1::-1]).astype(int)
    fabric=np.zeros(len(sk.ids),dtype=bool)
    pixels=image[xy[:,1].clip(0,image.shape[0]-1),xy[:,0].clip(0,image.shape[1]-1)]
    fabric[np.unique(tri[cloth(pixels)])]=True
    arms=[i for i,n in enumerate(sk.names) if n.startswith(("UpperArm","Forearm","Hand"))]
    return fabric&(np.sum(np.isin(sk.ids,arms)*sk.weights,1)<.25)


def benchmark():
    with np.load(CLOUD) as obs:
        return profiles(obs["points"],cloth(obs["colors"]),np.arange(.55,.851,.025),.025)


def test_motion(pts,faces,fab,goal):
    profile=profiles(pts,[fab]*len(pts),np.arange(.55,.851,.025),.025)
    error=abs(profile-goal)*1000
    values=[]
    for moved in pts:
        shape=trimesh.Trimesh(moved,faces,process=False)
        path=shape.section(plane_normal=[0,0,1],plane_origin=[0,0,1.20])
        loops=sorted([p[:,:2] for p in path.discrete if len(p)>5],key=lambda p:-np.prod(np.ptp(p,axis=0)))
        gaps=[]
        for sign in (1,-1):
            arm=arm_loop(loops,sign)
            gaps.append(0. if arm is None else loop_gap(loops[0],arm))
        values.append([len(loops),len(sections(moved,faces,1.33)),*gaps])
    nr,shoulder,a,b=np.array(values).T
    return dict(mean_mm=float(np.nanmean(error)),key22_mm=float(np.nanmean(error[22])),
            extent22_mm=float(np.nanmax(profile[22])*1000),arms=int(((a>0)&(b>0)).sum()),
            triple=int((nr==3).sum()),joined=int((shoulder==1).sum()),minimum_mm=[float(a.min()*1000),float(b.min()*1000)])


def stretch(pos,tri,uv,pts):
    x,_,z=pos[tri].mean(axis=1).T
    u,v=uv[tri].mean(axis=1).T
    pick=(z>.18)&(z<.74)&(x>-.315)&(u>.50)&(v<.89)
    selected=tri[pick]

    def edges(v):
        a,b,c=v[selected].transpose(1,0,2)
        return np.stack((b-a,c-a),axis=2)

    ref=edges(pos)
    area=np.linalg.norm(np.cross(ref[:,:,0],ref[:,:,1]),axis=1)*.5
    basis=np.linalg.pinv(ref)
    ratios=[np.linalg.svd(edges(frame)@basis,compute_uv=False)[:,0] for frame in pts]
    values=np.asarray(ratios).ravel()
    weight=np.tile(area,len(ratios))
    order=np.argsort(values)
    q=np.cumsum(weight[order])/weight.sum()
    return dict(p95=float(np.interp(.95,q,values[order])),
                over_2=float(weight[values>2].sum()/weight.sum()))


def priest(m,s,sp,tri,uv,xyz):
    from refine_pilot_robe import locked
    a=stretch(m.vertices[sp]*SCALE,tri,uv,xyz[:,sp])
    x,y,z=m.vertices.T*SCALE
    indices=np.flatnonzero(locked(s,m)[0])
    start,end=indices[z[indices].argmin()],indices[z[indices].argmax()]
    a["crook_range_mm"]=float(np.ptp(np.linalg.norm(xyz[:,start]-xyz[:,end],axis=1))*1000)
    return a


def quality(n,tag):
    seq,m,s,sp,tri,u,rgb=load(n)
    out=output_folder(tag,n)
    _,order=np.unique(sp,return_index=True)
    p=playback(out/"walk.glb")
    if len(p[0])!=seq.period or not np.array_equal(p[1],tri):
        raise ValueError("Check seam layout or pose count")
    pts=p[0][:,order].astype(float)
    ref,sk,split,f,uv,image=unpack(n)
    old=sk.points(ref.vertices)*SCALE
    if n=='villager_default':
        goal=benchmark()
        return [test_motion(old,ref.faces,fabric(sk,ref.faces,f,uv,image),goal),
                test_motion(pts,m.faces,fabric(s,m.faces,tri,u,rgb),goal)]
    if n=='priest':
        return [priest(ref,sk,split,f,uv,old),priest(m,s,sp,tri,u,pts)]
    if n=='lion':
        return [dict(floor_px=(v[:,:,2].min(1)/SCALE).tolist()) for v in (old,pts)]
    raise ValueError(n)


def audit(name,tag,dst):
    folder=output_folder(tag,name)
    checked(folder,"result.json")
    before,after=quality(name,tag)
    if name=="villager_default":
        if (min(after["minimum_mm"])<7. or after["arms"]!=45 or after["joined"]!=45 or
                not after["mean_mm"]<before["mean_mm"]):
            raise ValueError("Check the arm gap, shoulder or rear garment")
    if name=="priest":
        if (after["crook_range_mm"]>.01 or not after["p95"]<before["p95"]
                or not after["over_2"]<before["over_2"]):
            raise ValueError("Check the fabric or crook")
    if name=="lion":
        shift=np.abs(np.subtract(after["floor_px"],before["floor_px"]))
        after["max_shift_px"]=float(shift.max())
        if not after["max_shift_px"]<=.30:raise ValueError("Check ground contact")
    report=dict(name=name,before=before,after=after,model=sha(folder/"result.json"))
    if name=="villager_default":report["benchmark"]=sha(CLOUD)
    dst.mkdir(parents=True,exist_ok=False)
    save(dst/"quality.json",report)
    print(name,report if name!="lion" else after["max_shift_px"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("dest")
    parser.add_argument("names",nargs="+",choices=PILOTS)
    args=parser.parse_args()
    for name in args.names:
        audit(name,args.model,output_folder(args.dest,name))