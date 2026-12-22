from melee_preview import *
def horse_review(n,stage=None):
 s=geom(source(n) if stage is None else dest/n/stage/'assembly.glb')
 lib=native(ROOT)
 b=load_views(n)['basis']
 nodes=[k for k in s.items if s.items[k].skin==0]
 pair=combine(s.items,nodes[:1])
 chart=Image.new('RGB',(1400,982),'#263749')
 for j,(d,k) in enumerate([(16,5),(0,9),(20,21),(11,34)]):
    ctr=[0 if n==names[0] else .55,-1.16,.85]
    m=draw_any(lib,pair,b[d],ctr,3.2,1400,980,k)
    m=m.resize((700,490),Image.Resampling.LANCZOS)
    chart.paste(m,(j%2*700,j//2*490),m)
 chart.save(dest/n/('horse.png' if stage is None else 'horse2.png'))
