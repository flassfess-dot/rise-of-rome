"""Preserve the exposed knee volume during the backward stride of the phalanx."""
import numpy as np
from plate_solid import ramp, unit

def restore(x,rest,split,range_=.024,amp=.078):

    # Work in posed space so both sides of the greave seam see the same flow.
    a,b,c=rest.T
    mask=(np.arange(len(rest))<split)&(a>.052)&(a<.158)
    section=lambda h: np.median(x[:,mask&(abs(c-h)<.009)],axis=1)
    centre=section(.478)
    up=section(.524)-section(.45)
    up[:,0]=0
    up=unit(up)
    across=np.cross(up,np.array([1.,0.,0.]))
    y=x.copy()
    for k in range(len(x)):
        v=x[k,:split]
        local=v-centre[k]
        r=local@across[k]
        z=local@up[k]
        vx=local[:,0]
        u=np.exp(-(vx/.126)**2-(z/.163)**4)
        weight=ramp((centre[k,1]+.077)/.132)
        u*=weight
        brush=np.exp(-(r/.149)**2)
        dr=amp*np.tanh((r+.003)/range_)*u*brush
        # Broaden the short section at the greave seam and ease into the exposed knee.
        dr*=np.where(r>0,.82,.76)
        dr+=.010*u*brush
        y[k,:split]+=dr[:,None]*across[k]
        y[k,:split,1]-=.063*np.exp(-(vx/.158)**2-(z/.22)**4-(r/.214)**2)*weight
        y[k,:split,2]+=.01*u*brush
    # Keep the ankle, torso, hand and plate exactly as previously validated.
    limit=ramp((c-.29)/.11)*ramp((.81-c)/.152)*ramp((a+.067)/.085)
    y=x+(y-x)*limit[None,:,None]
    return y
