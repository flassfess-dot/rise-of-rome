"""An independent driver support, a pelvis and two articulated, planted legs."""
from dataclasses import replace
import numpy as np
from scipy.spatial.transform import Rotation

from refine_stance import ease
from refine_waist_sources import centre


def unit(x):
    length=np.linalg.norm(x,axis=-1,keepdims=True)
    if np.min(length)<1.e-7:raise ValueError("Degenerate direction")
    return x/length


def orient(old,new):
    a=unit(old)
    b=unit(new)
    cross=np.cross(a,b)
    dot=1.+np.sum(a*b,axis=-1)
    if np.min(dot)<.05:raise ValueError("Ambiguous leg turn")
    return Rotation.from_quat(np.column_stack([cross,dot])).as_matrix()


def reach(hip,knee,ankle,goal):
    # Preserve both bone lengths while the ankle stays on its support.
    thigh=np.linalg.norm(hip-knee)
    shin=np.linalg.norm(knee-ankle)
    dist=np.linalg.norm(goal-ankle,axis=1)
    axis=unit(goal-ankle)
    height=.5*(dist+(shin**2-thigh**2)/dist)
    r2=shin**2-height**2
    if np.min(r2)<1.:raise ValueError("Knee overextended "+str(np.min(r2)))
    # Keep the original direction of flexion, transported to the new stance axis.
    pole=knee-ankle
    flex=unit(pole-np.sum(pole*axis,axis=1)[:,None]*axis)
    return ankle+axis*height[:,None]+flex*np.sqrt(r2)[:,None]


def support(name):
    if name=="chariot_archer":
        return np.array([[[-15,47,114],[-18,44,89],[-15,61,66]],
                         [[4,36,114],[4,28,89],[4,42,66]]],float)
    twin=name=="scythed_chariot"
    return np.array([[[-15,70 if twin else 66,111],[-18,69 if twin else 67,85],[-14,91 if twin else 90,62]],
                     [[3,59 if twin else 56,111],[3,47 if twin else 45,85],[2,58 if twin else 57,62]]],float)


def weights(height,archer):
    z=height+(0. if archer else 4.)
    foot=1.-ease((z-63.)/10.)
    thigh=ease((z-81.)/15.)
    pelvis=ease((z-89.)/14.)
    pedestal=ease((height-117.)/14.)
    return np.column_stack([foot,(1.-foot)*(1.-thigh),thigh*(1.-pelvis),
                            thigh*pelvis*(1.-pedestal),pedestal])


def animate(skin,name,v,driver,inside,offset,amount):
    pivot=centre(name)
    pivot[2]=116.
    n=len(skin.names)
    frame=skin.names.index("Detail.Frame")
    if len(offset)!=len(skin.world) or len(offset)!=45 or np.any(inside&~driver):
        raise ValueError("Check driver motion")
    ids=skin.ids.copy()
    w=skin.weights.copy()
    keys=list(skin.names)
    parents=list(skin.parents)
    joints,tips=[],[]
    roles,poses=[],[]
    deck=skin.world[:,frame]
    bias=skin.pos[:,frame]-(deck@skin.joints[frame])
    def add(label,parent,origin,tip,transforms,translations):
        index=len(keys)
        keys.append("Driver."+label)
        parents.append(parent)
        joints.append(origin)
        tips.append(tip)
        roles.append(transforms)
        poses.append(translations)
        return index
    # Match the carrier's reference motion with a sibling, without parenting
    # any joint of the driver to the cart. Keep identical local interpolation.
    root=add("Support",0,skin.joints[frame],skin.tips[frame],deck,skin.pos[:,frame])
    ids[(ids==frame)&driver[:,None]]=root
    motion=(offset-offset.mean(0))*amount
    shift=motion[:,:3]
    turn=Rotation.from_rotvec(motion[:,3:]/22.).as_matrix()@deck
    centre_pos=deck@pivot+bias+shift
    pelvis=add("Pelvis",root,pivot,pivot+[0.,0.,12.],turn,centre_pos)
    floor=inside&(v[:,2]<135.)
    if np.any((ids[floor,0]!=root)|(w[floor,0]!=1.)):raise ValueError("Unexpected original weight")
    bends=[]
    for j,(hip,knee,ankle) in enumerate(support(name)):
        side=("L","R")[j]
        dest=centre_pos+turn@(hip-pivot)
        local=(deck.transpose(0,2,1)@(dest-bias)[...,None])[...,0]
        goal=reach(hip,knee,ankle,local)
        upper=deck@orient(knee-hip,goal-local)
        lower=deck@orient(ankle-knee,ankle-goal)
        pos=(deck@goal[...,None])[...,0]+bias
        a=add("Thigh."+side,pelvis,hip,knee,upper,dest)
        b=add("Shin."+side,a,knee,ankle,lower,pos)
        c=add("Foot."+side,b,ankle,ankle+[0.,-10.,-5.],deck,deck@ankle+bias)
        bends.append(np.ptp(goal,axis=0).tolist())
        pick=floor&((v[:,0]<-5.)==(j==0))
        values=weights(v[pick,2],name=="chariot_archer")
        order=np.argsort(-values,axis=1,kind="stable")[:,:4]
        ids[pick]=np.array([c,b,a,pelvis,root])[order]
        w[pick]=np.take_along_axis(values,order,axis=1)
    if (len(keys)>255 or np.max(abs(w.sum(1)-1.))>.00001 or np.any(ids[~driver]>=n)
            or np.any((ids==frame)&driver[:,None]&(w>0.))):
        raise ValueError("Wrong lower-body binding")
    return replace(skin,names=keys,parents=parents,joints=np.vstack([skin.joints,joints]),tips=np.vstack([skin.tips,tips]),
        world=np.concatenate([skin.world,np.stack(roles,1)],1),pos=np.concatenate([skin.pos,np.stack(poses,1)],1),
        ids=ids,weights=w),dict(claimed=int(floor.sum()),knees=bends,scale=amount)