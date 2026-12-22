from melee_io import *
def views(n):
    path=dest/n/'final'
    data=json.loads((path/'quality.json').read_text())
    ref=np.load(dest/n/'sprites.npy',mmap_mode='r')
    conf=load_views(n)
    lib=native(ROOT)
    compare=[combine(geom(a).items) for a in (source(n),path/'assembly.glb')]
    sheet=Image.new('RGB',(1400,790),'#1a2836')
    for i,(d,k) in enumerate([data['worst'],data['worst_change'],[16,21],[24,3]]):
        base=ref[d,k];a=base[:,:,3]>127
        l,t,r,b=Image.fromarray(base).getbbox()
        size=min(630/(r-l),319/(b-t))
        tiles=[]
        for q,f,uv,rgb,_ in compare:
            p=q[k]@conf['basis'][d].T/conf['scale']
            p[:,:2]+=conf['anchor']
            picture=render(lib,p,f,uv,rgb,len(base))
            u=picture[:,:,3]>127
            img=np.full((len(base),len(base),3),[26,40,54],np.uint8)
            img[u&a]=np.clip(.77*base[u&a,:3]+22,0,255).astype('uint8')
            img[u&~a]=[255,133,78];img[a&~u]=[92,228,222]
            tiles.append(Image.fromarray(img).crop((l-24,t-24,r+24,b+24)))
        for j,tile in enumerate(tiles):
            size=min(339/tile.width,350/tile.height)
            m=tile.resize((round(size*tile.width),round(size*tile.height)),Image.Resampling.NEAREST)
            xy=(i%2*700+j*344,i//2*380+31)
            sheet.paste(m,(xy[0]+(344-m.width)//2,xy[1]+(350-m.height)//2))
            ImageDraw.Draw(sheet).text((xy[0]+13,xy[1]-17),f"D{d:02}   ·   {k+1:02}     "+('ДО' if not j else 'ПОСЛЕ'),font=font(17,True),fill='white')
    ImageDraw.Draw(sheet).text((22,755),'Бирюзовый — нет в модели      /      Оранжевый — выходит за силуэт спрайта',font=font(18),fill='#b9ccdf')
    sheet.save(path/'differences.png')
