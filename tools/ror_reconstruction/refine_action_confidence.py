"""Show accepted prefixes and later reacquisitions without claiming recovered animation."""
import argparse
import csv
import json
from io import StringIO
import numpy as np
from PIL import Image,ImageDraw

from night_review import font
from night_worker import save,sha
from refine_action_review import ACTIONS,UNITS
from refine_action_track import accepted
from refine_source import output_folder


def summary(actions,upper,head,out):
    base=output_folder(out,"record").parent
    records={}
    refs={}
    output=StringIO()
    table=csv.writer(output,delimiter=";")
    table.writerow(["Модель","Область","Действие","Фаза","Рабочие ракурсы, доля совпадений",
                    "Контрольные ракурсы, доля совпадений","Контрольная ошибка RGB","В непрерывной серии"])
    for name in UNITS:
        body=output_folder(actions,name)
        for j,version in enumerate((actions,upper,head)):
            folder=output_folder(version,name)
            src=folder/("driver.json" if j else "registration.json")
            rec=json.loads(src.read_bytes())
            if j:
                check=json.loads((folder/"motion.json").read_bytes())
                if (rec.get("region","upper")!=("upper" if j==1 else "head") or check["source"]!=sha(src)
                    or rec["body"]!=sha(body/"body.glb")):raise ValueError("Check prior motion")
            else:
                if json.loads((body/"body.json").read_bytes())["files"][src.name]!=sha(src):
                    raise ValueError("Changed registration")
            refs[f"{name}/{j}"]=sha(src)
            for key in ACTIONS:
                action=rec["actions"][key]
                a=np.asarray(action["rows"])
                n=accepted(a[:,12:15])
                if a.shape!=(45,15) or n!=action["accepted"] or not np.isfinite(a).all():
                    raise ValueError("Unexpected confidence table")
                for phase,row in enumerate(a):
                    table.writerow([name,["body","upper","head"][j],key,phase+1,row[14],row[11],row[10],int(phase<n)])
                records[name,j,key]=n,a[:,14]>=.66
    base.mkdir(parents=True,exist_ok=False)
    (base/"confidence.csv").write_bytes(output.getvalue().encode("utf-8-sig"))
    canvas=Image.new("RGB",(1820,1056),"#0d1723")
    pen=ImageDraw.Draw(canvas)
    white,grey,bright="#edf5fd","#b6cadd","#70e2c6"
    colors=[bright,"#f8c575","#3b4e60"]
    def text(x,y,label,size=22,c=white,b=False,side="la"):
        pen.text((x,y),label,font=font(size,b),anchor=side,fill=c)
    text(32,18,"Колесницы    /    Где удаётся проследить движение",36,white,True)
    text(32,73,"Каждая полоска показывает 45 фаз. Число справа — длина непрерывной серии с первой фазы.",24,grey)
    for k,title in enumerate(["Ходьба","Ожидание","Атака","Падение"]):
        x=282+380*k
        text(x,134,title,26,white,True)
        text(x+341,137,"Фаз",20,grey,False,"ra")
    counts={}
    for i,(name,title) in enumerate(UNITS.items()):
        y=189+i*232
        pen.rounded_rectangle((24,y,1795,y+217),radius=13,fill="#152535")
        text(45,y+10,title,26,white,True)
        counts[name]=[]
        for j,label in enumerate(["Кузов","Верх тела","Область головы"]):
            line=y+64+51*j
            text(46,line,label,22,grey)
            counts[name].append([])
            for k,action in enumerate(ACTIONS):
                x=282+380*k
                n,ok=records[name,j,action]
                counts[name][-1].append(n)
                for p,good in enumerate(ok):
                    left=x+p*6+(p//5)*2
                    pen.rectangle((left,line+2,left+4,line+25),fill=colors[0 if p<n else 1 if good else 2])
                text(x+341,line,str(n),24,bright if n==45 else white,True,"ra")
    for x,label,c in zip([36,595,1267],["Непрерывная серия","Порог пройден после разрыва","Ниже порога"],colors):
        pen.rounded_rectangle((x,908,x+25,933),radius=4,fill=c)
        text(x+39,905,label,23)
    text(35,958,"Порог достигнут, когда у 66 % опорных точек или более ошибка RGB меньше 15 из 255 на 24 рабочих ракурсах.",22,grey)
    text(35,997,"Ещё 8 ракурсов оставлены для проверки движения. Прохождение порога само по себе не подтверждает качество модели.",22,grey)
    canvas.save(base/"confidence.png")
    save(base/"summary.json",dict(files={f.name:sha(f) for f in base.iterdir()},refs=refs,counts=counts))
    print(counts)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("actions","upper","head","out"):parser.add_argument(key)
    args=parser.parse_args()
    summary(args.actions,args.upper,args.head,args.out)