"""Calibrate the cross section once in the wheel rest frame, then keep it rigid."""
import json
import numpy as np
from refine_rolling import controls,rims
from refine_wheels import AXLES,observations,periodic


def narrow(mesh,skin,name,metrics,bind,gain,depth):
    wheel=rims(mesh,skin)
    joints=controls(skin)
    rest=mesh.vertices
    phi=np.radians(metrics["phase"]+bind*metrics["step"])
    sector=2*np.pi/metrics["spokes"]
    radius,width=AXLES[name][3:5]
    result=mesh.copy()
    def ease(x):
        f=np.clip(x,0.,1.)
        return f*f*(3.-2.*f)
    for j,ids in zip(joints,wheel):
        x,y,z=(rest[ids]-skin.joints[j]).T
        r=np.hypot(y,z)
        theta=np.arctan2(z,y)
        a=(theta-phi+sector/2)%sector-sector/2
        fade=ease((r-7.5)/8.)*ease((radius-width-1.-r)/8.)
        tangent=(r*np.sin(a)-.009*r)*fade
        shift=tangent*gain
        result.vertices[ids]+=np.column_stack([-x*fade*depth,shift*np.sin(theta-a),-shift*np.cos(theta-a)])
    return result


def check_surface(before,after):
    if not np.array_equal(before.faces,after.faces) or not after.is_volume:raise ValueError("Broken topology")
    edge=after.edges_unique_length/before.edges_unique_length
    area=(before.triangles_cross*after.triangles_cross).sum(1)/np.square(before.triangles_cross).sum(1)
    delta=np.linalg.norm(after.vertices-before.vertices,axis=1)
    if not (0<delta.max()<=1. and .70<=edge.min()<=edge.max()<=1.30 and area.min()>=.43):
        raise ValueError("Spoke adjustment is outside the safe range")
    return dict(maximum_px=float(delta.max()),area_min=float(area.min()),edge_min=float(edge.min()),
                edge_max=float(edge.max()),adjusted=int(np.count_nonzero(delta)))


def reshape(src,seq,mesh,skin,bind,options):
    gain,depth=options
    if not (0<=gain<=.3 and 0<=depth<=.3):raise ValueError("Invalid wheel adjustment")
    metrics=periodic(observations(seq))
    report=json.loads((src/"wheels.json").read_bytes())
    if report["source"]!=metrics:raise ValueError("Mismatched profile source")
    after=narrow(mesh,skin,seq.unit.name,metrics,bind,gain,depth)
    data=check_surface(mesh,after)
    data.update(spokes=metrics["spokes"],gain=gain,depth=depth,prior_mae=report["profile_mae_after"],
                prior_coverage=report["refined"]["coverage"],goal=metrics["coverage"])
    return after,data