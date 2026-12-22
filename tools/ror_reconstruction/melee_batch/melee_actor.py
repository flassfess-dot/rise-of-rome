from melee_paint import *
from scipy.ndimage import gaussian_filter,median_filter

def neck(y,z):
    # This analytic piece spans the two sources and the narrow joining strip.
    t=y+.382*(z-1.41)
    band=seam(t+.046,.131)
    lam=.56+.57*sat((z-1.301)/.22)+.074*np.cos(81*z+11*y)
    steel=tint([98,99,102],lam*(1.02-.62*edge(band,.009)+.22*edge(band-.013,.012)))
    skin=tint([78,52,32],.77+.22*np.cos(18*z+2*y))
    edge0=1.285-.26*(y+1.635)
    return blend(skin,steel,sat((z-edge0+.038)/.048))

def actor_pixels(s,data,slot,mode='single'):
    # Retain sharp, repeatable markings. Repair patches where a nearby piece of
    # equipment used to occlude the surface during texture extraction.
    side=len(s.img[slot])
    out=s.img[slot].copy()
    mat=np.full_like(out,[255,224,0])
    ok=np.zeros((side,side),bool)
    for key,o,i,j,k,p,N in pixels(s,slot,side):
        x,y,z=p.T
        ref,weighted=mixref(data[key])
        target=ref[k];conf=weighted[k]
        color=out[i,j].astype(float)
        # 3D neighbourhood instead of a global denoiser across UV seams.
        _,ix=cKDTree(p).query(p,k=11,workers=4)
        med=np.median(color[ix],axis=1)
        error=np.max(abs(med-color),1)
        srcerror=np.max(abs(color-target),1)
        outlier=sat((error-11)/37)*(.97-.66*(srcerror<18)*conf)
        color=blend(color,med,outlier)
        color=blend(color,target,.19*conf*sat((48-srcerror)/24))
        metal=np.zeros(len(color))
        if slot==2:
            # Rim light on the free hand and bracers, retain coloured clothing and boots.
            free=(x>.102)&(y<.238)&(z>1.196)&(z<1.53)
            bad=free&((color[:,2]>color[:,0])|(color[:,0]<75))
            color[bad]=tint([148,93,61],light(N))[bad]
            cloth=(abs(x)<.232)&(y>.24)&(z>.94)&(z<1.23)
            good=cloth&(color[:,0]>color[:,2]*.94)
            color[good]=blend(color,tint([121,99,81],.64+.29*light(N)),.59*sat((error-3)/26))[good]
            gold=(z>1.39)&(z<2.19)&(color[:,0]>color[:,2]*1.86)&(x<-.175)
            if mode=='single':gold|=(x>.156)&(y<.365)&(z>1.367)&(color[:,0]>color[:,2]*2.)
            metal[gold]=.53
            if mode=='twin':
                metal[(color[:,2]>color[:,0]*1.6)&(z>1.5)]=.31
        elif key=='Horse':
            # Small crupper/trace shadows are occlusion artefacts. Restore
            # the blue cloth and the spotted coat on either side of the shaft.
            outer=abs(x)
            # Fit one continuous seam through the occluded region. Estimate
            # missing cloth and coat samples only from the same material.
            seam_y=-.729+.042*np.clip(1.28-z,0,.7)+.009*np.sin(9*z)
            chest=-1.298+.043*np.sin(6*z)
            cloth=(y>chest)&(y<seam_y)&(z>.595)&(z<1.53)
            t=color[:,2]-color[:,0]
            line=1.092+.147*(y+.475)**2
            shade=sat((.162-abs(line-z))/.102)*sat((outer-.095)/.11)*sat((y+1.39)/.14)*sat((-.024-y)/.183)
            # Pull colours from nearby uncontaminated 3D surface points. Avoid
            # discontinuities where an occluding shaft begins or ends.
            def fill(mask,donors):
                ids=np.flatnonzero(donors)
                dist,idx=cKDTree(p[ids]).query(p[mask],k=24,workers=4)
                weight=1/np.maximum(dist,.004)**2
                return np.einsum('nk,nkj->nj',weight,color[ids[idx]])/weight.sum(1,keepdims=True)
            stable=(shade<.13)
            blue=cloth&(t>43)&stable&(color[:,2]>75)
            patch=cloth&((shade>.002)|(t<43))
            azure=color.copy()
            azure[patch]=fill(patch,blue)
            azlight=sat((z-.853)/.511)
            val=(.34+.62*azlight+.045*N[:,2]+.025*np.sin(15*z+3*y))
            azure[patch]=azure[patch]*.22+tint([39,36,212],val)[patch]*.78
            fold=.97+.056*np.sin(28*y+4*z)+.045*np.sin(56*y-3*z+2.*np.sin(9*z))
            azure[patch]*=fold[patch,None]
            cover=np.maximum(shade,sat((53-t)/30))*patch
            color=blend(color,azure,cover)
            rear=(y>=seam_y)&(y<-.05)&(z>.71)&(z<1.5)
            patch=rear&((shade>.002)|(t>10))
            valid=rear&stable&(color[:,0]>color[:,2]+8)&(color[:,0]>38)
            coat=color.copy()
            coat[patch]=fill(patch,valid)
            creamy=sat((z-.89)/.42)
            coat[patch]=.27*coat[patch]+.73*blend([54,36,25],[177,137,109],creamy)[patch]
            color=blend(color,coat,sat(np.maximum(shade,(t+4)/25))*patch)
            if mode=='twin':
                # End the donor's crupper at the different team harness.
                crupper=(y>-.47)&(y<.025)&(z>.94)&(z<1.17)&(outer>.125)
                color[crupper]=blend(color,blend([58,40,28],[151,111,85],creamy),.77*sat((color[:,0]-color[:,2]-29)/51))[crupper]
            # Dark narrow stitched edge at the blue cloth boundary.
            color*=1.-(.25*edge(y-seam_y,.008)*(z>.72)*(z<1.481))[:,None]
            # Restore dapples on the croup and hoof contrast with local high-pass detail.
            rump=(y>-.60)&(y<-.125)&(z>1.10)&(color[:,0]>color[:,2])
            color+=np.clip(color-med,-13,13)*(.29*rump[:,None])
            if mode=='twin':
                # The armoured team has a scalloped breastplate below the gorget.
                a=outer*.62-(y+1.4)*.89
                down=.652+.31*abs(y+1.52)
                up=1.076+.28*sat((y+1.85)/.64)+.08*(outer-.25)
                breast=(y< -1.26)&(z>down)&(z<up)&(y> -1.947)
                u=(a-.04*z*.74)
                row=np.floor((z-down)/.045)
                sc=seam(u+.029*(row%2),.058)/.029
                groove=((z-down)%.045)/.045-.45*sc*sc
                shade=np.clip(.64+.36*N[:,2]+.25*outer+.25*sat((z-.69)/.43),.34,1.26)
                value=shade*(.85+.61*edge(groove-.39,.14)-.51*edge(groove-.11,.113)-.2*edge(sc-.97,.117))
                value*=.6+.5*edge(sc-.42,.23)+.14*np.sin(97*z+20*y)
                mail=tint([99,101,103],value)
                band=np.minimum(z-down,up-z)
                mail[band<.026]=tint([75,72,65],shade+.31*edge(band-.012,.004))[band<.026]
                color[breast]=mail[breast]
                metal[breast]=.7
                gorget=(z>=up-.015)&(y> -1.536)&(y< -1.246)
                shine=.55+.23*N[:,2]-.30*edge(y+1.49,.018)+.57*edge(y+1.424,.024)+.34*edge(y+1.3,.011)
                shine*=.83+.24*edge(seam(z,.128),.022)+.17*sat((z-1.10)/.31)
                color[gorget]=tint([98,99,105],shine)[gorget]
                metal[gorget]=.69
                # Bronze tie and dark clasp across the yoke.
                band=gorget&(abs(z-1.293)<.037)&(outer>.145)
                color[band]=tint([153,107,55],.65+.55*edge(z-1.311,.008)+.17*np.sin(146*y))[band]
                # Continue the neck plates down to the strap.
                reach=-y+(z-1.1)*.86
                plate=(reach>1.591)&(z>1.235)
                coat=neck(y,z)
                color[plate]=coat[plate];metal[plate]=.69
                # A continuous blue panel replaces stray shaft pixels on the duplicate.
                m=cloth&(y>=-1.261)&(y<-.7)
                color[m]=blend(color,azure,.09+.4*(t<32))[m]
            else:
                collar=(y> -1.46)&(y< -1.294)&(z>1.13)
                metal[collar]=.58
                p=tint([126,86,47],.73+.33*light(N)+.39*edge(seam(z,.100),.012))
                color[collar]=blend(color,p,.39+.55*(t>10))[collar]
            hoof=(z<.153)&(color[:,0]<65)
            color[hoof]=np.maximum(color[hoof],np.array([17,14,12]))
        else:
            steel=(color[:,2]+11>color[:,0])&(z>.71)&(y< -1.29)
            value=.83+.25*light(N)+.065*np.cos(y*52.+4*z)
            color[steel]=np.clip(color[steel]*value[steel,None]+(color[steel]-med[steel])*.39,8,207)
            metal[steel]=.73
            reach=-y+(z-1.1)*.86
            fade=sat((2.055-reach)/.127)
            color=blend(color,neck(y,z),fade)
            metal[:]=metal*(1-fade)+fade*.65*sat((z-1.205)/.065)
        out[i,j]=np.clip(color,0,255).astype('uint8')
        mat[i,j,1]=np.rint(220-121*metal).astype('uint8')
        mat[i,j,2]=np.rint(metal*255).astype('uint8')
        ok[i,j]=True
    return feather(np.concatenate([out,mat],axis=-1),ok,3)
