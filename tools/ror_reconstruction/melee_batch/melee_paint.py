"""Material reconstruction in rest space with evidence from the registered, unfiltered sprites."""
from melee_io import *
from melee_writer import normals
from refine_shield_fit import face_pass,visible
from scipy.ndimage import distance_transform_edt,maximum_filter,gaussian_filter
from scipy.interpolate import PchipInterpolator

def pixels(s,slot,side):
    keys=[key for key,o in s.items.items() if o.slot==slot]
    base=[s.items[k] for k in keys]
    uv=np.vstack([o.uv for o in base])*(side-1)
    f=np.vstack([o.f+i for o,i in zip(base,np.cumsum([0]+[len(o.v) for o in base]))]).astype(np.int32)
    pix=visible(native(ROOT),np.c_[uv,np.zeros(len(uv))],face_pass(f),side)
    off=0
    j,i=np.nonzero(pix>=0)
    idx=pix[j,i]
    for key,o in zip(keys,base):
        m=(idx>=off)&(idx<off+len(o.f))
        y,x,k=j[m],i[m],idx[m]-off
        tri=o.f[k]
        grid=(o.uv*(side-1))[tri]
        u=np.concatenate((grid,np.zeros((*grid.shape[:2],1))),axis=2)
        b=trimesh.triangles.points_to_barycentric(u,np.column_stack([x,y,x*0]))
        b=np.nan_to_num(b).clip(0,1)
        b/=np.maximum(b.sum(1,keepdims=True),1.e-12)
        _,ix,inv=np.unique(o.v,axis=0,return_index=True,return_inverse=True)
        inv=inv.ravel()
        nv=normals(o.v[ix],inv[o.f])[inv]
        p=np.einsum('ij,ijk->ik',b,o.v[tri])
        n=np.einsum('ij,ijk->ik',b,nv[tri])
        yield key,o,y,x,k,p,n
        off+=len(o.f)

def feather(img,ok,radius):
    # Populate unused texels next to UV seams without crossing a triangle.
    from scipy.ndimage import binary_dilation
    y,x=np.nonzero(binary_dilation(ok,iterations=radius)&(~ok))
    known=np.column_stack(np.where(ok))
    _,i=cKDTree(known).query(np.column_stack([y,x]),workers=4)
    img[y,x]=img[tuple(known[i].T)]
    return img

def blend(a,b,g):return (1-g[:,None])*a+g[:,None]*b
def tint(rgb,g):return np.array(rgb)*g[:,None]
def sat(x):return np.clip(x,0.,1.)
def lum(rgb):return rgb@np.array([.32,.53,.15])
def edge(d,s):return np.exp(-np.square(d/s))
def seam(d,period):return abs((d+period*.5)%period-period*.5)
def light(n):
    return .81+.29*n[:,2]+.12*n[:,0]-.12*n[:,1]
def mixref(hist):
    # Discard directions with little evidence for a face. Median resists occlusions.
    a=hist[:,:,1]
    h=hist[:,:,2:]/np.maximum(a[:,:,None],1.)
    keep=(a>=(a.max(0,keepdims=True)*.23))&(a>2)
    perface=(a*keep)
    target=(h*perface[:,:,None]).sum(0)/np.maximum(perface.sum(0)[:,None],1)
    conf=sat(perface.sum(0)/130.)
    return target,conf

def coach(n,key,p,N,old,ref,conf):
    twin=n==names[1]
    x,y,z=p.T
    r=np.hypot(y-.85,z-.506)
    th=np.arctan2(z-.506,y-.85)
    side=abs(x)
    metal=np.zeros(len(x),float)
    lam=light(N)
    if key=='Painted box':
        # The rolled top, curved tail, bottom rail, and belt use one continuous
        # material profile on both sides, including the interior face.
        if twin:
            top=PchipInterpolator([-.05,.14,.42,.76,1.08,1.27,1.36,1.44,1.486],
                       [1.35,1.392,1.307,1.258,1.235,1.203,1.18,1.079,1.008])(y)
            bottom=np.interp(y,[0,.1,.215,.32,.5,.75,1.15,1.49],[1.26,1.08,.88,.57,.53,.541,.52,.52])
        else:
            top=PchipInterpolator([-.05,.10,.46,.8,1.09,1.21,1.32,1.376,1.427],
                       [1.357,1.371,1.29,1.213,1.158,1.139,1.075,1.015,.951])(y)
            bottom=np.interp(y,[-.04,.02,.1,.205,.32,.57,1.03,1.16,1.29,1.37,1.426],
                            [1.2,1.16,.94,.752,.563,.553,.534,.566,.642,.73,.847])
        # On the nose, measure distance horizontally to the leading edge.
        # The same longitudinal coordinate occurs at multiple different heights.
        nose=np.interp(z,[.53,.61,.68,.74,.806,.88,.95,1.02,1.08,1.15,1.22,1.29,1.36],
              [.36,.339,.303,.263,.23,.192,.16,.126,.089,.059,.03,.004,-.009] if twin else
              [.336,.294,.243,.185,.146,.114,.085,.064,.043,.023,-.003,-.02,-.029])
        near=(y<.49)
        bottom[near]=np.maximum(.532,z[near]-np.maximum((y[near]-nose[near])*.86,.0))
        height=top-z
        ds=np.minimum.reduce([height,z-bottom,(1.472 if twin else 1.409)-y])
        # Gentle shift at the front follows the rolled shoulders.
        u=y+.49*side
        v=height+.023*np.cos(y*3.2)
        h=.64+.15*np.sin(y*4.7-.85)+.12*x+.37*sat((z-.63)/.52)
        prior=lum(old)
        h=h*.84+.16*np.clip(prior/32,.45,1.4)
        if twin:
            stroke=seam(u+.048*v+.013*np.sin(10*v+u*5),.061)
            h*=1-.32*edge(stroke,.005)+.08*np.cos(u*89+v*3)+.065*np.cos(u*155-v*4)
            color=tint([23,22,126],h)
            belt=np.minimum(abs(height-.285-.023*np.cos(5*y))-.066,ds-.066)
            stripe=abs(height-.285-.023*np.cos(5*y))<.085
            rim=.64+.36*lam+.38*edge(ds-.018,.008)-.4*edge(ds-.047,.005)
            m=tint([83,86,92],rim)
            m[stripe]=tint([66,66,71],(.6+.25*lam+.42*edge(belt+.007,.006)-.18*edge(belt+.02,.004)))[stripe]
            m+=tint([77,76,71],edge(seam(u,.148),.009)*edge(belt+.022,.009))
            m*=np.clip(.75+.23*np.cos(belt*103)+.28*N[:,2],.54,1.36)[:,None]
            color=blend(color,m,sat(.5-belt/.009))
            metal=.74*sat(.5-belt/.009)
        else:
            row=np.floor(v/.056)
            a=seam(u+.035*(row%2),.07)/.035
            scallop=(v%.056)/.056+.31*a*a
            h*=1-.5*edge(scallop-.975,.11)+.28*edge(scallop-.79,.1)-.2*edge(a-.94,.09)
            color=tint([24,23,137],h)
            m=tint([132,92,55],(.69+.26*lam+.33*edge(ds-.01,.007)-.27*edge(ds-.034,.005)+.29*N[:,2]))
            m+=tint([63,56,52],edge(seam(u,.115),.007)*edge(ds-.023,.006))
            color=blend(color,m,sat((.054-ds)/.012))
            metal=.57*sat((.054-ds)/.012)
        # Preserve stable broad shading, avoid sampling blue over gilded edges.
        use=(np.max(abs(color-ref),1)<53)*conf*.29
        color=blend(color,ref,use)
    elif key.startswith('Wheel') or key=='Hubs':
        inner=side<.765
        # The pitch of the eight spokes is intrinsic to the turning wheel.
        a=seam(th,np.pi/4)
        shade=.85+.13*N[:,2]+.19*abs(N[:,0])+.036*np.sin(th*12+np.sin(r*83))
        wood=tint([155,105,56] if not twin else [137,93,47],shade*(.91+.046*np.cos(31*a)+.03*np.sin(r*37+3*th)))
        wood*=np.where(inner,.8,1.)[:,None]
        wood+=tint([27,21,12],edge(r-.104,.009)+edge(r-.374,.007))
        relief=1.-.36*edge(seam(th+.095,np.pi/8),.013)+.13*np.cos(4*th+.35)+.12*np.sin(r*240+2*np.cos(8*th))
        ring=tint([112,77,43],relief*(.75+.17*abs(N[:,0])+.36*edge(r-.413,.009)-.28*edge(r-.479,.006)))
        ring+=tint([86,76,51],edge(seam(th+.046,np.pi/8),.011)*edge(r-.451,.007))
        shoulder=.74+.25*abs(N[:,0])+.45*edge(r-.505,.004)+.12*np.sin(th*6.+1.2)
        iron=tint([97,98,102],shoulder)
        iron+=tint([20,22,22],edge(r-.518,.004))
        color=blend(wood,ring,sat((r-.395)/.012))
        color=blend(color,iron,sat((r-.490)/.008))
        hub=tint([92,92,96] if twin else [128,84,45],.84+.37*N[:,2]+.12*np.sin(side*141)+.27*edge(r-.052,.006))
        color=blend(color,hub,sat((.102-r)/.019))
        metal=np.select([r>.493,r>.401,r<.089],[.81,.49,.59],default=.025)
        if twin:
            blade=side>.899
            steel=tint([106,107,112],.77+.39*N[:,2]+.24*abs(N[:,1])+.33*abs(N[:,0])+.4*sat((side-1.42)/.14))
            steel*=np.where(side<1.005,.63,1.)[:,None]
            color[blade]=steel[blade];metal[blade]=.86
        color=blend(color,ref,.31*conf*(np.max(abs(ref-color),axis=1)<60))
    else:
        wood=np.sin(92*x+34*z+2*np.sin(12*y+5*x))+.37*np.sin(171*x+19*y+65*z)
        val=.88+.094*wood+.23*N[:,2]+.08*abs(N[:,0])
        if key=='Wooden floor':
            board=seam(x+.017,.119)
            close=edge(board,.004)
            nail=edge(board-.025,.006)*edge(seam(y-.504,.547),.007)
            val+=.095*np.cos(np.floor((x+.017)/.119)*6.91)
            val*=1-.62*close+.23*edge(board-.007,.003)-.61*nail
            color=tint([113,76,41],val)
        elif key in ('Shafts','Drawbar'):
            # No coat pixels on the underside of the shafts or the pole.
            grain=.052*np.sin(179*z+.34*np.sin(y*8))
            color=tint([171,119,68],val+grain)
            distance=np.min(abs(y[:,None]-np.array([-1.83,-1.37,-1.20,-.26] if twin else [-1.368,-1.259,-.193])),axis=1)
            scale=sat((.039-distance)/.008)
            metal=.66*scale
            band=tint([95,85,72] if twin else [147,97,46],.58+.48*lam+.48*edge(distance-.026,.005))
            color=blend(color,band,scale)
        else:
            color=tint([93,61,35] if key=='Wooden frame' else [97,64,37],val)
            if key=='Hitch':
                t=(z>1.06 if not twin else z>.95)|(z<.565)
                color[t]=tint([104,83,56],lam)[t];metal[t]=.49
        use=conf*(np.max(abs(ref-color),1)<48)*.2
        color=blend(color,ref,use)
    # Reintroduce low-frequency illumination from the original atlas. Average
    # in 3D within each part so that blue paint cannot bleed onto wood or iron.
    if key=='Painted box' or key.startswith('Wheel') or key in ('Hubs','Shafts','Drawbar'):
        points=np.c_[p,N*.017]
        tree=cKDTree(points)
        base=np.empty_like(color)
        for start in range(0,len(p),45000):
            sl=slice(start,start+45000)
            d,ids=tree.query(points[sl],k=27,workers=4)
            weight=np.exp(-np.square(d/.019))
            base[sl]=np.einsum('nk,nkj->nj',weight,old[ids])/weight.sum(1,keepdims=True)
        if key=='Painted box':
            blue=base[:,2]-base[:,0]
            painted=sat((blue-9)/24)
            # Original border widths win at contact points. The continuous new
            # pattern supplies relief on the blue panels and their dark returns.
            chroma=sat((color[:,2]-color[:,0]-11)/19)
            bg=blend(base,ref,conf*.17)
            same=sat(1.-abs(painted-chroma))
            fac=np.clip((lum(bg)+6)/(lum(color)+6),.33,1.3)
            lit=color*(.28+.72*fac)[:,None]
            color=blend(bg,lit,same*(.37+.24*painted))
            if not twin:color+=tint([4,3,13],painted*chroma*.61)
            metal=(1.-painted)*np.where(twin,.74,.57)
        else:
            fac=np.clip((lum(base)+6)/(lum(color)+6),.27,1.21)
            acc=sat((base[:,0]-base[:,2]+8)/24) if key in ('Drawbar','Shafts') else np.ones(len(x))
            lit=color*(.21+.79*fac[:,None])
            if key.startswith('Wheel'):
                keep=1.-sat((side-.889)/.016)
                strength=.56*keep
                color=blend(color,blend(lit,base,strength),keep)
            else:
                color=blend(color,blend(lit,base,.46*acc),acc)
    rough=206-111*metal
    channels=np.column_stack([np.full(len(x),255.),rough,metal*255])
    return np.clip(np.c_[color,channels],0,255).astype('uint8')

def cart_maps(n,s,data):
    # 1.5x for the narrow rolled rims. Keep source UV islands intact.
    size=2688
    im=np.zeros((size,size,6),np.uint8)
    ok=np.zeros((size,size),bool)
    for key,o,i,j,k,p,N in pixels(s,1,size):
        h,c=mixref(data[key])
        x,y=np.rint(np.c_[j,i]*((len(o.rgb)-1)/(size-1))).astype(int).T
        old=o.rgb[y,x].astype(float)
        im[i,j]=coach(n,key,p,N,old,h[k],c[k])
        ok[i,j]=True
    im=feather(im,ok,5)
    return im[:,:,:3].copy(),im[:,:,3:].copy()
