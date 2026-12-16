"""Reconstruct the staggered stance in each high-sided carriage while preserving its existing tracks."""
import numpy as np

from refine_stance import ease


def crew(v,tags,name):
    """Asymmetric support and a fitted tunic for the two high-sided bodies."""
    if name not in ("chariot","scythed_chariot"):raise ValueError("Check high-sided rig")
    team=name=="scythed_chariot"
    x,y,z=v.T
    chosen=(tags=="Driver")&(y>23.)&(z<114.)&(np.abs(x+3.)<37.)
    result=v.copy()
    # Use a common affine bias over both sides of the joined hem.
    twist=-(x+3.)/18.
    delta=np.column_stack([1.8*twist-4.9,(4.1 if team else 7.1)*twist+(1.6 if team else 3.),
                           .3+2.2*twist if team else -2.-1.65*twist])
    # Reduce the vertical tilt at the long, nearly coplanar faces at knee level.
    delta[:,2]*=.75 if team else .4
    result+=delta*(ease((114.-z)/14.)*ease((z-76.)/16.)*chosen)[:,None]
    for near in (True,False):
        pick=chosen&((x< -3.)==near)&(z<92.)
        h,ix,count=np.unique(np.round(z[pick],3),return_inverse=True,return_counts=True)
        if len(h)!=12 or np.any(count!=20):raise ValueError("Unexpected boot sections")
        old=np.array([v[pick,:2][ix==i].mean(0) for i in range(len(h))])
        u,w=(v[pick,:2]-old[ix]).T
        angle=np.radians(-44. if near else 8.)*ease((78.-z[pick])/14.)
        girth=np.interp(z[pick],[52.,61.,68.,75.,82.,90.],[1.,1.,.96,.82,.86,.96])
        tu=girth*(u*np.cos(angle)-w*np.sin(angle))
        tw=girth*(u*np.sin(angle)+w*np.cos(angle))
        if near:
            a,b=(-16.,87.) if team else (-16.,86.)
            centers=[(a,b),(a,b),(a+.1,b),(a+1.,b+1.),(a+2.4,b+3.),(a+2.5,b+3.5),
                     (a+2.,b+3.7),(a+1.,b+3.),(a,b+1.6),(-17.5,83.8),(-18.,79.),(-18.,74.)]
            if team:centers[-3:]=[(-17.4,83.1),(-18.,80.),(-18.,76.)]
        else:
            a,b=(2.65,53.3) if team else (2.65,52.)
            centers=[(a,b),(a,b),(a,b),(a-.1,b+1.6),(a-.7,b+4.),(a-.8,b+4.8),
                     (a-.6,b+4.4),(a-.5,b+3.5),(a-.35,b+3.),(a,b+2.),(a+.35,b+1.5),(a+.4,b+2.1)]
        goal=np.asarray(centers)[ix]+np.column_stack([tu,tw])
        weight=ease((96.-z[pick])/8.)
        result[pick,:2]+=(goal-result[pick,:2])*weight[:,None]
    return result


def export_crew(source,seq,base,parent,body,skin,shape,tags,scale,sole):
    import json
    from refine_opening_uv import write
    from refine_color import refine,samples
    from refine_wood_color import support_map
    from refine_stance_paint import finish_stance
    from night_worker import sha
    size=write(source/"walk.glb",base,parent,body,skin,shape,np.arange(len(body.vertices)),
               np.arange(len(parent.faces)),scale,extent=0)
    meta=json.loads((source/"corrective.json").read_bytes())
    tile=meta["standing"]["tile"]
    side=tile["side"]
    start=size-side
    rays,raw=samples(seq,30,base,rows=seq.period,cap=seq.period*32*seq.orbit.canvas_size**2)
    uv=rays[:,:2]*(size-1)
    view=rays[(uv>=start).all(1)].clone()
    del rays,uv
    view[:,:2]=(view[:,:2]*(size-1)-start)/(side-1)
    support=support_map(view,side,0)
    settings=dict(passes=46,diffusion=.16,anchor=.03,robust_floor=3.0)
    obs=refine(raw[start:,start:].copy(),view,**settings)
    texture,details=finish_stance(base,source,body,tags,scale,start,side,obs,support,sole)
    details.update(rays=len(view),texels=int((support>=1.).sum()),source=sha(source/"walk.glb"))
    tile["stance"]=details
    settings.update(all_visible=True,rays=len(view))
    return texture,tile,settings