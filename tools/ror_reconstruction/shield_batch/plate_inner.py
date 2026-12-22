"""Reject projected sleeves and skin on the inside of a shield."""
from scipy.ndimage import gaussian_filter
import numpy as np
from plate_solid import ramp

def finish_inner(atlas,a):
    # Luminance and hues of the inner panels come from the observed reverse.
    # Average around rings so that highlights from a single view do not paint
    # a ghost of the forearm. Keep the existing grain of the wooden buckler.
    y,x=(np.indices((1024,1024),dtype=np.float32)-512)/480
    r=a.profile(x*a.w,-y*a.h)[0]
    old=atlas[1024:,1024:].astype(np.float32)
    front=atlas[:1024,1024:].astype(np.float32)
    if a.sling:
        rgb=front*.60+[12,5,0]
        rgb*=1-.19*ramp((r-.76)/.19)[:,:,None]
    else:
        rr=np.minimum(np.rint(r*96).astype(int),96)
        sampled=old[::4,::4]
        ring=rr[::4,::4]
        xs=x[::4,::4]
        palette=[]
        for i in range(97):
            local=(abs(ring-i)<3)&(xs<.1)
            valid=sampled[local]
            if not len(valid):valid=sampled[abs(ring-i)<3]
            palette.append(np.median(valid,axis=0))
        plate=gaussian_filter(np.array(palette),(1.2,0))[rr]
        def band(radius,wide=.008):
            return np.exp(-((r-radius)/wide)**2)[:,:,None]
        # Use the paint family on the unobserved part of each inner panel.
        if a.name=='broadsword':
            base=np.array([85,54,31])*(.91+.14*r[:,:,None])
            rgb=.64*base+.36*plate
            rgb+=band(.78,.013)*[13,10,7]-band(.76,.009)*14
        elif a.name=='hoplite':
            base=np.array([20,20,95])+(ramp((r-.474)/.028)[:,:,None])*[84,50,-55]
            base+=ramp((r-.75)/.03)[:,:,None]*[-12,14,44]
            rgb=plate*.43+base*.57
            rgb+=band(.49)*22-band(.52)*15+band(.77)*28-band(.79)*16
        elif a.rect:
            base=[17,20,80]+ramp((r-.906)/.014)[:,:,None]*[47,43,-5]
            rgb=plate*.23+base*.77
            rgb+=band(.745)*[29,25,19]-band(.77)*16+band(.9)*19
        else:
            base=[18,17,85]+ramp((r-.79)/.04)[:,:,None]*[88,55,-46]
            rgb=plate*.30+base*.70+band(.81)*13-band(.79)*10
        detail=old-gaussian_filter(old,(6,6,0))
        rgb+=.31*np.clip(detail,-13,13)
    # Subtle curvature shading, rolled lip and contact shadows of the actual mounts.
    rgb=rgb*(.98-.095*y-.09*x-.22*r**5)[:,:,None]
    rgb+=np.exp(-((r-.976)/.006)**2)[:,:,None]*[42,40,37]
    mounts=[(u,v) for u in (-.062,.062) for v in (-.105,.105)] if a.sling else [(0,-.104),(0,.104)]
    for u,v in mounts:
        distance=np.hypot(x*a.w-u,y*a.h-v)
        rgb*=1-.62*np.exp(-(distance/.029)**2)[:,:,None]
        edge=np.exp(-((distance-.022)/.0025)**2)[:,:,None]
        rgb+=edge*[36,26,13]
    atlas[1024:,1024:]=np.clip(rgb,1,255)
