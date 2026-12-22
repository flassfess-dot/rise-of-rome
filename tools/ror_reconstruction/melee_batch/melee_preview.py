from melee_io import *

def draw_any(lib,pair,b,origin,w,width,height,k=-1,flat=False):
    q,f,uv,rgb,v=pair
    points=v if k<0 else q[k]
    p=(points-origin)@b.T
    z=width/w
    p[:,:2]=p[:,:2]*z+[width/2,height/2]
    if flat:
        A,B,C=points[f].transpose(1,0,2)
        fn=np.cross(B-A,C-A)
        fn/=np.maximum(np.linalg.norm(fn,axis=1)[:,None],1.e-14)
        vn=np.zeros_like(points)
        for t in f.T:np.add.at(vn,t,fn)
        vn/=np.maximum(np.linalg.norm(vn,axis=1)[:,None],1.e-14)
        intensity=np.clip((vn@b.T)@np.array([-.31,-.62,.65]),0,1)*.7+.26
        uv=np.column_stack([intensity,intensity]).astype(np.float32)
        rgb=(np.linspace(0,1,128)[None,:,None]*np.ones((128,1,1))*[211,228,244]).astype(np.uint8)
    return Image.fromarray(render(lib,p,f,uv,rgb,max(width,height))[:height,:width])

def overview(n,stage=None):
    lib=native(ROOT)
    data=geom(source(n) if stage is None else dest/n/stage)
    b=load_views(n)['basis']
    items=data.items
    short=('Driver','Cart','Horse')
    panel=Image.new('RGB',(3*448,3*344),'#243346')
    pen=ImageDraw.Draw(panel)
    for i,group in enumerate(short):
        if i==0:ls=[key for key,v in items.items() if v.skin==2]
        if i==1:ls=[key for key,v in items.items() if v.skin==1]
        if i==2:ls=[key for key,v in items.items() if v.skin==0]
        pair=combine(items,ls)
        v=pair[-1]
        center=(v.min(0)+v.max(0))/2
        for j,d in enumerate([16,6,25]):
            proj=(v-center)@b[d].T
            origin=center+((proj.min(0)+proj.max(0))*.5)@b[d]
            width=max(np.ptp(proj[:,0]),np.ptp(proj[:,1])*448/308)*1.055
            m=draw_any(lib,pair,b[d],origin,width,896,616,-1,j!=0)
            tile=m.resize((440,303),Image.Resampling.LANCZOS)
            x,y=j*448,344*i
            panel.paste(tile,(x,y+27),tile)
            pen.text((x+4,y+2),f'{group}   D{d:02}',font=font(17),fill='white')
    panel.save(dest/n/('structure.png' if stage is None else 'revised.png'))
