"""Fit the top of the archer's painted box and its eight fittings in a single rigid pose."""
import numpy as np

from refine_joinery import check_metric
from refine_posts import layout


# From the midline to the rear, one row per construction station.
# Height along the slanted wall, outward shift, longitudinal shift, relative flare.
# CORNERS holds xyz translations and three radial scale deltas above each fixed seat.
CROWN = (
    (0.15513764,0.0,8.074e-05,6.433e-05),
    (0.72817014,-0.67368273,-0.00165558,0.00070144),
    (1.84689578,-0.5073744,-0.01593144,0.00530723),
    (3.37074476,0.63466532,-0.08676161,0.02792338),
    (4.8576058,2.53582124,-0.31745905,0.10264355),
    (5.44810805,3.98730043,-0.80646952,0.26632324),
    (4.45308509,4.17248542,-1.45919462,0.49839198),
    (2.47488862,3.598047,-2.02235517,0.70092756),
    (0.58515765,3.10012928,-2.58254597,0.78801275),
    (-0.67644514,2.98242694,-3.63438451,0.74806638),
    (-1.04465579,3.27212609,-5.12704569,0.6007207),
    (0.12824484,3.7726579,-6.225908,0.38785976),
    (2.66934863,4.07762295,-6.38452284,0.18920175),
    (4.29814382,3.73947306,-5.61575807,0.06351673),
    (4.29104213,2.6428541,-4.14169157,0.00519394),
    (4.07581335,1.29728018,-2.33311808,-0.01096477),
    (3.87899873,0.23686017,-0.55606323,0.02536845),
    (3.11201556,-0.440809,0.68760541,0.10752481),
    (2.41769776,-0.72482078,1.02992315,0.1078105),
    (1.83352115,-0.43608104,0.7059124,-0.06009655),
    (0.39753164,0.51809979,0.13685224,-0.24333716),
    (-1.37885891,1.89820515,-0.44819308,-0.27057479),
    (-2.89819114,3.23856456,-0.65646345,-0.1170774),
    (-4.84184901,4.19267247,-0.07907681,0.17955504),
    (-7.20731589,4.71253095,0.86683648,0.51114305),
    (-8.08436496,4.72261919,1.19479377,0.68223662),
    (-6.23338797,4.18823515,0.48387328,0.58608903),
    (-3.40902537,3.54753576,-0.70651331,0.33860055),
    (-1.27301563,3.01478919,-1.49247374,0.11859667),
    (0.07298172,2.35008872,-1.61671702,-0.02972455),
    (0.46693136,1.66891974,-1.48486722,-0.16421087),
    (0.12035169,1.27805325,-1.4672001,-0.30593692),
    (-0.08401314,1.10732314,-1.49675854,-0.40259644),
    (0.47996374,0.92122709,-1.35932666,-0.42006709),
    (1.72475161,0.68553287,-1.21481019,-0.38950762),
    (2.68976403,0.49732501,-1.3221402,-0.33258715),
)
CORNERS = (
  (
    (0.5151,-0.6885,-4.06925,-0.08282494,0.18232304,0.0),
    (-0.918,-0.2397,0.52228672,-0.24716396,0.0551903,0.0),
  ),
  (
    (0.2958,-1.1118,-2.3715,-0.24765632,0.0,0.0),
    (-0.1581,0.255,0.0,-0.10869254,0.0,0.0),
  ),
  (
    (1.14055575,-0.11780025,-0.63954,0.19117288,0.08362863,0.0),
    (1.44748422,-1.61787471,-0.60268571,0.34695965,0.20403361,0.0),
    (1.66485847,-3.57355328,-1.13209074,0.59995338,0.33718947,0.0),
    (1.76874372,-4.39437513,-0.80414765,0.27150287,0.36255564,0.0),
    (1.43836938,-4.99639378,-0.81600163,0.02604195,0.40067269,0.0),
  ),
  (
    (-0.83028,0.17913982,-0.24030851,-0.08675798,0.0276811,0.08596125),
    (-0.24485103,0.73489103,-0.50965058,-0.20552103,0.07119632,0.18775664),
    (0.22282589,0.62280571,-1.03431827,-0.26107018,-0.08887922,0.08596125),
    (0.35006865,0.19156177,-1.6473,-0.38976282,-0.22487118,0.00824945),
    (0.43859658,0.16932175,-1.95231827,-0.17481619,-0.29123485,0.00016594),
  ),
  (
    (-0.74715,0.16575,-2.73315,-0.3575044,0.37617922,0.0),
    (0.54078445,-1.6065,-0.27637504,-0.06816349,0.1722274,0.0),
  ),
  (
    (-0.0255,0.0,-0.355825,-0.00402682,0.0,0.0),
    (0.0,-0.03315,0.0663,-0.00805363,0.0,0.0),
  ),
  (
    (0.01167475,3.20088865,-2.56901508,0.10824682,0.55752707,0.49624066),
    (0.2254,1.30397918,-3.5811183,-0.10446558,0.52280635,0.22719553),
    (0.05247475,-0.01573261,0.90475263,-0.23387947,0.63455918,0.02180329),
    (-0.31252961,-0.66194073,-1.37634085,-0.35728413,0.28031652,0.00043859),
    (-2.34997746,-1.61878656,2.13654701,-0.17355972,0.02685813,1.85e-06),
  ),
  (
    (1.7748,-0.18012082,-4.93476509,0.49495665,0.6519919,0.26801996),
    (0.42029103,0.9449407,-3.21282265,-0.15110103,0.24342242,-0.05691383),
    (0.8002341,-0.29503729,0.13675056,-0.62479152,0.52131933,-0.50158314),
    (0.84231135,-0.02144113,2.88021982,-0.52864671,0.29963834,-0.463929),
    (-0.13259658,-1.1026274,-0.33893559,-0.1743037,0.03108358,-0.14929987),
  ),
)


def profile(rings):
    """Move the bevel with the top edge and keep the bottom four pairs of rows fixed."""
    if rings.shape!=(71,16,3) or not np.allclose(rings,rings[::-1]*[-1.,1.,1.],atol=1.e-6,rtol=0.):
        raise ValueError("Check symmetric painted wall")
    axes=np.stack([rings[:,4]-rings[:,3],rings[:,11]-rings[:,12]],axis=1)
    if np.min(axes[:,:,2])<25.:raise ValueError("Unexpected wall height")
    axes/=axes[:,:,2:]
    h,x,y,flare=np.asarray(CROWN)[abs(np.arange(71)-35)].T
    out=rings.copy()
    top=rings[:,4:12]
    result=out[:,4:12]
    result+=np.repeat(axes,4,axis=1)*h[:,None,None]
    result[:,:,0]+=np.sign(top[:,:,0])*x[:,None]
    result[:,:,1]+=y[:,None]
    result+=.5*(top-top[:,::-1])*flare[:,None,None]
    thickness=np.linalg.norm(result[:,:4]-result[:,7:3:-1],axis=2)
    if (thickness.min()<1. or not np.allclose(out,out[::-1]*[-1.,1.,1.],atol=1.e-6,rtol=0.)
            or np.any(out[:,4,2]<=out[:,3,2]) or np.any(out[:,11,2]<=out[:,12,2])):
        raise ValueError("Pinched or asymmetric wall")
    return out


def reshape(v,tags):
    out=v.copy()
    wall=tags=="Body"
    out[wall]=profile(v[wall].reshape(-1,16,3)).reshape(-1,3)
    for i,(_,_,post,trims,n) in enumerate(layout(v,tags)):
        for j,trim in enumerate(trims):
            indices=trim[:-2].reshape(-1,n)[1:]
            values=np.asarray(CORNERS[2*i+j])
            if values.shape!=(len(indices),6):raise ValueError("Different trim sections")
            old=v[indices]
            out[indices]+=values[:,None,:3]+(old-old.mean(1,keepdims=True))*values[:,None,3:]
            out[trim[-1]]+=values[-1,:3]
            if not np.array_equal(v[trim[:n]],out[trim[:n]]) or not np.array_equal(v[trim[-2]],out[trim[-2]]):
                raise ValueError("Shifted fitting seat")
    return out


def apply(source,body,rig,shape,points,tags):
    from night_worker import sha
    from refine_suite import verified
    from refine_fit import Skin
    from refine_legs import skin_points
    if source.name!="chariot_archer" or not verified(source):
        raise ValueError("Check the standing archer with fitted supports")
    other=Skin.load(source/"skin.npz")
    with np.load(source/"standing.npz") as parts,np.load(source/"correction.npz") as raw, \
            np.load(source/"surface.npz") as surf:
        checks=[(body.vertices,raw["base"]),(body.faces,surf["f"]),(points,raw["points"]),
                (tags,parts["roles"]),(shape,raw["shape"])]
        checks.extend((getattr(other,k),val) for k,val in vars(rig).items())
        if any(not np.array_equal(a,b) for a,b in checks) or "Brace" not in tags:
            raise ValueError("Different assembly before fitting upper body")
    pos=reshape(body.vertices,tags)
    model=body.copy()
    model.vertices=pos
    if not model.is_volume or model.area_faces.min()<1.e-7:raise ValueError("Invalid bevel or trim")
    metric=check_metric(body.vertices,pos,body.faces)
    moved=np.any(pos!=body.vertices,axis=1)
    if (set(tags[moved])!={"Body","Trim"} or np.any(shape[:,moved])
            or not np.all(rig.ids[moved,0]==rig.names.index("Detail.Frame"))
            or not np.all(rig.weights[moved,0]==1.)):
        raise ValueError("Unexpected moving surface")
    actual=points.copy()
    actual[:,moved]=skin_points(pos[moved],rig.ids[moved],rig.weights[moved],rig.joints,rig.world,rig.pos)
    counts={t:int((moved&(tags==t)).sum()) for t in ("Body","Trim")}
    info=dict(source=sha(source/"walk.glb"),version=source.parent.name,rest=metric,changed=counts)
    return model,actual,info