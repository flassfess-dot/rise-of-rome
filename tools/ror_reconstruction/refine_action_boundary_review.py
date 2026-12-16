"""Show shared negative evidence on the original rigid body and its frame."""
import argparse
import json
from PIL import Image,ImageDraw
import numpy as np

from night_hull import native,render
from night_review import font
from night_worker import sha,throttle
from refine_action_boundaries import marks
from refine_action_export import load_body
from refine_action_review import ACTIONS,UNITS
from refine_cabin_review import projection
from refine_source import ROOT,output_folder
from rig_gltf import read_glb,accessor


def sheet(source,output):
    lib=native(ROOT)
    page=Image.new("RGB",(1620,1120),"#10161f")
    pen=ImageDraw.Draw(page)
    pen.text((28,20),"Где рама выходит за силуэт",font=font(35,True),fill="#f0f5ff")
    pen.text((28,74),"Проверены ходьба, покой, атака и первые 9 фаз падения. Точки показаны поверх геометрии, включая скрытые стороны.",font=font(22),fill="#b1c6da")
    for x,label in [(470,"Кузов и рама"),(915,"Рама снизу"),(1366,"Рама в профиль")]:
        pen.text((x,135),label,font=font(22,True),fill="#71ead2",anchor="mm")
    for i,(name,title) in enumerate(UNITS.items()):
        folder=output_folder(source,name)
        dest=output_folder(output,name)
        rec=json.loads((dest/"evidence.json").read_bytes())
        if (rec["source"]!=sha(folder/"body.glb") or rec["samples"]!=sha(dest/"evidence.npz")
            or rec["rows"]!=sha(dest/"vertices.csv")):raise ValueError("Check evidence")
        with np.load(dest/"evidence.npz") as pack:
            votes=marks([pack[k] for k in ACTIONS])
            strict=(votes[:,np.arange(32)%4!=2].sum(1)>=3).all(0)
            ids=pack["indices"][strict]
            if not np.all(pack["roles"][strict]=="Wooden frame"):raise ValueError("New region")
        tree,buf=read_glb(folder/"body.glb")
        part=np.concatenate([np.repeat(m["name"],len(accessor(tree,buf,m["primitives"][0]["attributes"]["POSITION"]))) for m in tree["meshes"]])
        v,f,u,rgb,_=load_body(folder)
        y=164+i*283
        pen.text((26,y+78),title,font=font(21,True),fill="#eef5ff")
        pen.text((26,y+120),f'Точек в раме    {len(ids)}',font=font(20),fill="#ffcc78")
        pen.text((26,y+157),f'Подтверждено    {rec["all"][1]}',font=font(18),fill="#b1c6da")
        for j,(heading,elev) in enumerate(((30,24),(0,-90),(0,0))):
            tri=f if not j else f[part[f[:,0]]=="Wooden frame"]
            q=v@projection(heading,elev).T
            region=q[tri.flatten(),:2]
            s=min(397./max(np.ptp(region[:,0]),.001),238./max(np.ptp(region[:,1]),.001))
            q[:,:2]-=(region.min(0)+region.max(0))/2
            q*=s
            q[:,:2]+=[219.,134.]
            chart=Image.fromarray(render(lib,q,np.ascontiguousarray(tri),u,rgb,438)[:269])
            x=251+449*j
            pen.rounded_rectangle((x,y,x+437,y+268),8,fill="#223040")
            page.paste(chart,(x,y),chart)
            for a,b in q[ids,:2]:
                pen.ellipse((x+a-5,y+b-5,x+a+5,y+b+5),fill="#ffc153",outline="#381a04",width=2)
    pen.text((27,1031),"В каждой анимации отмеченная вершина выступала более чем на два пикселя не менее половины времени как минимум в трёх из 24 камер.",font=font(19),fill="#eef5ff")
    pen.text((27,1070),"Проверка по остальным восьми камерам ходьбы. Выступ может быть связан с формой, привязкой или движением объекта.",font=font(19),fill="#b1c6da")
    page.save(output_folder(output,"review").parent/"frame.png")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("output")
    args=parser.parse_args()
    throttle(2)
    sheet(args.source,args.output)