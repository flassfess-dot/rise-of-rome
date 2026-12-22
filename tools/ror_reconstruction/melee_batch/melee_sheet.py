from melee_io import *
def sheet(n,stage='trial'):
    a=load_views(n)
    ref=np.load(dest/n/'sprites.npy',mmap_mode='r')
    lib=native(ROOT)
    out=Image.new('RGB',(1400,1312),'#233446')
    p0=combine(geom(source(n)).items)
    p1=combine(geom(dest/n/stage/'assembly.glb').items)
    for idx,(view,k) in enumerate([(16,9),(0,14),(21,33),(8,32)]):
        images=[Image.fromarray(ref[view,k])]
        for q,f,uv,rgb,_ in (p0,p1):
            t=q[k]@a['basis'][view].T/a['scale'];t[:,:2]+=a['anchor']
            images.append(Image.fromarray(render(lib,t,f,uv,rgb,len(ref[view,k]))))
        pp=np.array([i.getbbox() for i in images])
        l,t=pp[:,:2].min(0);r,b=pp[:,2:].max(0)
        scale=min(457/(r-l),320/(b-t))
        for j,m in enumerate(images):
            view=m.crop((l,t,r,b)).resize((round(scale*(r-l)),round(scale*(b-t))),Image.Resampling.BICUBIC)
            out.paste(view,(j*466+(466-view.width)//2,idx*328+(328-view.height)//2),view)
    out.save(dest/n/(stage+'_actual.png'))
