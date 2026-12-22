"""Resolve the reviewed assembly from the manifest, not from GLB directory order."""
import numpy as np, json,csv
from PIL import Image,ImageDraw
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from refine_source import ASSETS,PixelCentre,discover
from rig_gltf import read_glb,accessor
from night_review import font
from night_worker import sha
from watchmesh import ROOT5 as out,SRC


def inventory():
    base=SRC.parent
    db=discover(ASSETS)
    files={r['Код']:r for r in csv.DictReader((base/'audit.csv').open(encoding='utf-8-sig'),delimiter=';')}
    out.mkdir(parents=True,exist_ok=True)
    pic=Image.new("RGB",(5*330,9*186),"#212d3e")
    pen=ImageDraw.Draw(pic)
    rows={}
    for i,n in enumerate(sorted(db)):
      glb=base/files[n]['GLB']
      seq=PixelCentre(db[n])
      x=i%5*330;y=i//5*186
      pen.text((x+3,y+1),files[n]['Модель'],font=font(15),fill='#ffffff')
      t,b=read_glb(glb)
      counts=[]
      for mesh in t['meshes']:
        for a in mesh['primitives']:
          v=accessor(t,b,a['attributes']['POSITION'])
          _,inv=np.unique(v.round(6),axis=0,return_inverse=True)
          f=inv.reshape(-1)[accessor(t,b,a['indices']).reshape(-1,3)]
          e=np.concatenate([f[:,:2],f[:,1:]])
          k,c=connected_components(coo_matrix((np.ones(len(e)),e.T),shape=(inv.max()+1,)*2),directed=False)
          counts.append(sorted(np.bincount(c).tolist(),reverse=True))
      rows[n]=dict(counts=counts,meshes=[g.get('name','') for g in t['meshes']],phases=seq.period,path=glb.name,sha=sha(glb))
      for tile,d in enumerate([8,15,21]):
        a=seq.frame(d,seq.period//3)
        a=a.crop(a.getbbox()); k=min(106/a.width,153/a.height);a=a.resize((round(a.width*k),round(a.height*k)),Image.Resampling.LANCZOS)
        pic.paste(a,(x+tile*109+(109-a.width)//2,y+22+(153-a.height)//2),a)

    pic.save(out/'all.png')
    (out/'inventory.json').write_text(json.dumps(rows,indent=2))
