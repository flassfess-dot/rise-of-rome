from melee_io import *
def overview(n,keys=(0,8,12,16,19,24),k=10):
    data=np.load(dest/n/'sprites.npy',mmap_mode='r')
    chart=Image.new('RGB',(1404,710),'#1c2a38')
    for j,d in enumerate(keys):
        im=Image.fromarray(data[d,k])
        im=im.crop(im.getbbox());s=min(458/im.width,332/im.height)
        im=im.resize((round(s*im.width),round(s*im.height)),Image.Resampling.BICUBIC)
        x=j%3*468;y=j//3*355
        chart.paste(im,(x+(468-im.width)//2,y+20+(332-im.height)//2),im)
        ImageDraw.Draw(chart).text((x+4,y),f'{n} D{d:02} · {k+1}',font=font(16,True),fill='white')
    chart.save(dest/n/'ref.png')
def seeds(n):
    d=dest/n
    data=np.load(d/'Driver.npz')
    q=data['v']@TO_GLTF
    c=q[data['f']].mean(1)
    picks=[]
    for y in [-.534,-.389,-.236,.015,.29,.47,.68,1.016,1.18,1.34,1.48]:
        p=[-.332+.145*y,y,2.001+.367*y]
        picks.append(cKDTree(c).query(p)[1])
    for p in [[-.228,.854,2.369],[.205,.38,1.412],[-.045,.52,1.98],[0,.58,1.64]]:
        picks.append(cKDTree(c).query(p)[1])
    np.savez(d/'weapon-picks.npz',face=np.array([picks]))
    print(n,c[picks[-4:]].round(2))
