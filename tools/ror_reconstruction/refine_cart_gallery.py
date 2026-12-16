"""Local stills and video review of the unmodified exports at registered camera angles."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from night_hull import render,native
from night_worker import save,sha,throttle
from refine_source import ROOT,discover,ASSETS,PixelCentre,output_folder
from rig_gltf import read_mesh

UNITS={"chariot_archer":"Колесница с лучником","chariot":"Обычная колесница","scythed_chariot":"Серпоносная колесница"}
MODES=["Оригинал","В сборе","Без возницы","Возница","Крашеный короб","Рама и пол","Без кузова","Расхождения"]
PHASE=5


def stills(name,version,out):
    src=output_folder(version,name)
    directory=output_folder(out,name)
    if not (directory/"parts.json").is_file():raise ValueError("Publish assembly first")
    seq=PixelCentre(discover(ASSETS)[name])
    render_stills(seq,src,directory)
    from refine_cart_error import survey
    survey(seq,src,directory,PHASE)
    print("Views",name,len(MODES)*32,flush=True)


def render_stills(seq,src,directory,atlas=None):
    lib=native(ROOT)
    path=src/"walk.glb"
    model=sha(path)
    v,_,faces,uv,rgb=read_mesh(path)
    if atlas is not None:
        if atlas.shape!=rgb.shape:raise ValueError("Different atlas size")
        rgb=atlas
    from scipy.spatial import cKDTree
    with np.load(src/"standing.npz") as parts, np.load(src/"correction.npz") as data:
        error,ids=cKDTree(data["base"]).query(v/float(data["scale"]))
        if error.max()>.0004 or len(np.unique(ids))!=len(data["base"]):raise ValueError("Check geometry")
        tags=parts["roles"][ids]
        xyz=data["points"][PHASE,ids]
    if np.any(tags[faces]!=tags[faces[:,:1]]):raise ValueError("Shared faces")
    part=tags[faces[:,0]]
    actor=part=="Driver"
    masks=[np.ones(len(part),bool),~actor,actor,part=="Body",
           np.isin(part,["Deck","Frame","Hitch","Drawbar"]),~np.isin(part,["Body","Rail","Upright","Trim","Brace"])]
    if not all(m.any() for m in masks):raise ValueError("Missing component")
    # Use the same camera and crop for the original, assembly, and each isolation.
    # Supersampling is only for the viewer. Published scores use native sprite resolution.
    o=seq.orbit
    size=432
    tiles=[Image.new("RGB",(size*8,size*4),"#121c27") for _ in MODES[:-1]]
    for d in range(32):
        basis=o.basis(d,30)
        location=(d%8*size,d//8*size)
        image=seq.frame(d,PHASE)
        # Uniform square crop around the centre of the game's registered canvas.
        margin=(o.canvas_size-size)//2
        image=image.crop((margin,margin,margin+size,margin+size))
        tiles[0].paste(image,location,image)
        q=xyz@basis.T
        q[:,:2]=(q[:,:2]+o.anchor-margin+.5)*2.-.5
        for canvas,mask in zip(tiles[1:],masks):
            image=Image.fromarray(render(lib,q,np.ascontiguousarray(faces[mask],dtype=np.int32),
                                      np.ascontiguousarray(uv,np.float32),rgb,size*2))
            scene=Image.new("RGB",image.size,"#121c27")
            scene.paste(image,(0,0),image)
            canvas.paste(scene.resize((size,size),Image.Resampling.LANCZOS),location)
    info={}
    for i,canvas in enumerate(tiles):
        path=directory/f"turn{i}.webp"
        canvas.save(path,quality=95,method=3,lossless=i==0)
        info[path.name]=sha(path)
    save(directory/"stills.json",dict(files=info,phase=PHASE,source=model,tiles=size))


HTML="""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Колесницы · Поворот и движение</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0d141e;color:#e8eef5;font:16px/1.5 system-ui,sans-serif}
main{width:min(1160px,96%);margin:28px auto 80px}h1{font-size:clamp(25px,4vw,36px);line-height:1.15}
h2{font-size:21px;margin:32px 0 10px}header,.row,nav{display:flex;flex-wrap:wrap;align-items:center;gap:8px}
header{justify-content:space-between}a{color:#7ee7d6;text-underline-offset:4px}header a{margin-left:14px}
button{color:#d6e5f5;border:1px solid #38516b;background:#172537;font:inherit;cursor:pointer;padding:7px 13px;border-radius:8px}
button:hover{background:#2a4057}button[aria-pressed=true]{color:#10262d;background:#80e1d4;border-color:#80e1d4}
figcaption{padding:10px 8px;text-align:center;color:#b1ccdf;font-weight:600}figure{background:#121c27;margin:0;border-radius:10px;overflow:hidden;flex:1}
.pair{display:flex;gap:8px;margin:16px 0}canvas{display:block;width:100%;height:auto;touch-action:pan-y;cursor:ew-resize}
input{flex:1;accent-color:#7ee7d6;min-width:100px}video{display:block;width:100%;margin:12px auto;border-radius:10px}
p{color:#b4c6d6}b{color:#fafafa}#stat{border-left:3px solid #6fa7d6;padding-left:13px;font-variant-numeric:tabular-nums}
small{color:#91acbf}button:focus-visible,a:focus-visible{outline:2px solid #ffc981;outline-offset:3px}
#separate[hidden],#shadow[hidden]{display:none}#separate a{margin-right:15px}
#key{display:inline-block;width:90px;font-variant-numeric:tabular-nums}
@media(max-width:680px){button{font-size:14px;padding:7px 10px}header a{margin:0 12px 0 0}.pair{flex-flow:column}canvas{max-width:430px;margin:auto}}
</style></head>
<body><main>
<header><h1>Колесницы</h1><div>%%OVERVIEW%%<a id="glb">Модель GLB</a><a id="mp4">Крупный план</a><a id="proof">Проверки</a></div></header>
<nav id="units" aria-label="Выбор колесницы"></nav>
<p id="stat"></p>
<div id="separate" hidden>
<nav><a id="cart" download>Колесница без возницы · GLB</a><a id="driver" download>Возница · GLB</a><a id="paired">Движение отдельных моделей</a></nav>
<p>Для раздельного импорта оба файла используют одинаковые координаты и фазы. У каждого своя копия скелета. В файле пустой колесницы дерево продолжено под ступнями. В полной сборке тени на полу сохранены.</p>
</div>
<h2>Детали в 32 ракурсах</h2>
<p>Перетащите изображение в сторону или выберите ракурс ползунком. Сравните спрайт с целой моделью, скройте возницу или оставьте одну деталь. В режиме «Расхождения» видно, где силуэты расходятся.</p>
<div class="row"><nav id="filter" aria-label="Видимые части"></nav><button id="zoom" aria-pressed="false">Увеличить</button><button id="shadow" aria-pressed="false" hidden>Тени от ног</button></div>
<div class="pair"><figure><figcaption>Оригинал · фаза 06 из 45</figcaption><canvas width="432" height="432" id="original"></canvas></figure>
<figure><figcaption id="title"></figcaption><canvas width="432" height="432" id="model"></canvas></figure></div>
<div class="row"><button id="back" aria-label="Предыдущий ракурс">←</button><input id="dial" aria-label="Ракурс" type="range" min="0" max="31" value="8"><button id="next" aria-label="Следующий ракурс">→</button><b id="key"></b></div>
<p id="note"></p>
<section id="issues" hidden>
<p><b style="color:#ffb74c">Оранжевый</b> показывает, где у модели отсутствуют пиксели спрайта. <b style="color:#4bdaf1">Голубой</b> выделяет пиксели модели за границей исходного силуэта.</p>
<p id="detail"></p><small>Показана шестая фаза. Числа усреднены по всем 45 фазам выбранного ракурса. Участки за контуром относятся к ближайшей видимой поверхности. Недостающие пиксели к частям модели не привязываются.</small>
</section>
<h2>Цикл движения</h2>
<p>Сверху показан спрайт рядом с предыдущей и новой моделями. Внизу показаны возница, пустой кузов и раздвинутые для осмотра детали.</p>
<div id="jump" class="row"></div>
<video id="film" controls playsinline preload="metadata"></video>
<div class="row"><button id="repeat" aria-pressed="false">Повторять выбранный ракурс</button><button id="slow" aria-pressed="false">Скорость ×0,5</button></div>
<h2>Что проверено</h2>
<p>Совпадение силуэта считаем по площади пересечения и объединения масок. Берём среднее по 32 ракурсам и 45 фазам. Этот показатель не оценивает цвет или устройство кузова. На видео показаны восемь направлений, по три секунды на каждое.</p>
<p>В Blender проверены все 45 фаз и переход к началу цикла, включая опору обеих стоп на полигоны пола. Проверка движения базовой модели охватывает 5 760 положений. Скрытые участки одежды, ног и внутренней стороны кузова восстановлены приблизительно. Степень совпадения посчитана для полной модели с возницей.</p>
</main><script>
const units=%%UNITS%%,modes=%%MODES%%,el=id=>document.getElementById(id);
let unit=0,mode=1,direction=8,block=3,loop=false,zoom=false,shadow=false;
const film=el('film'),images=new Map(),num=n=>String(n).padStart(2,'0');
const fmt=x=>(x*100).toFixed(2).replace('.',',')+'%';
function switcher(where,items,choose) {
  items.forEach((text,i)=>{
    const b=document.createElement('button');b.textContent=text;
    b.addEventListener('click',()=>choose(i));el(where).append(b)
  })
}
function active(name,idx){[...el(name).children].forEach((b,j)=>b.setAttribute('aria-pressed',j===idx))}
function draw(name,idx) {
  const source=units[unit].separate&&(idx===3||(!shadow&&(idx===2||idx===5||(idx===4&&units[unit].lining))))?'piece':'turn';
  const file=units[unit].name+'/'+source+idx+'.webp',c=el(name),ctx=c.getContext('2d');
  if(!images.has(file)){
    const img=new Image();images.set(file,img);
    img.onload=paint;img.src=file
  }
  ctx.clearRect(0,0,c.width,c.height);
  const a=images.get(file);
  const [x,y,w]=zoom?units[unit].focus[direction]:[0,0,432];
  if(a.complete&&a.naturalWidth)ctx.drawImage(a,direction%8*432+x,Math.floor(direction/8)*432+y,w,w,0,0,432,432)
}
function paint(){
  draw('original',0);draw('model',mode);el('title').textContent=modes[mode]+' · D'+num(direction);
  el('key').textContent='D'+num(direction)+' / 32';el('dial').value=direction;active('filter',mode-1);
  el('issues').hidden=mode!==7;
  const lining=units[unit].lining;
  el('shadow').hidden=!units[unit].separate||(mode!==2&&mode!==5&&!(lining&&mode===4));
  el('shadow').textContent=lining?'Текстура из сборки':'Тени от ног';
  if(!el('shadow').hidden)el('title').textContent+=lining
    ?(shadow?' · текстура из сборки':' · пустая колесница')
    :(shadow?' · с тенью':' · чистый настил');
  if(mode===7){
    const row=units[unit].errors[direction];
    el('detail').textContent='D'+num(direction)+' · Среднее совпадение '+fmt(row.score)+'. В среднем на кадр не хватает '+row.missing+' пикс. За контуром остаётся '+row.extra+' пикс. Из них '+row.top+' пикс. даёт '+row.part+'.'
  }
}
function rotate(n){direction=((n%32)+32)%32;paint()}
function choose(i){
  film.pause();unit=i;images.clear();const r=units[i];
  active('units',i);el('glb').href=r.name+'/assembly.glb';el('proof').href=r.name+'/verified.json';
  el('separate').hidden=!r.separate;
  if(r.separate){
    el('cart').href=r.name+'/cart.glb';el('driver').href=r.name+'/driver.glb';
    el('paired').href='separate.mp4'
  }
  el('mp4').href=r.name+'/compare.mp4';film.poster=r.name+'/D08.png';film.src=r.name+'/compare.mp4';
  block=0;el('repeat').setAttribute('aria-pressed',loop=false);el('slow').setAttribute('aria-pressed',false);
  film.playbackRate=1;active('jump',block);
  el('stat').textContent=r.nodes+' объектов на одном скелете. Среднее совпадение силуэта с оригиналом у предыдущей модели '+fmt(r.previous)+', у новой '+fmt(r.now)+'. Средняя ошибка цвета RGB у прежней модели '+r.oldColor.toFixed(2).replace('.',',')+', у новой '+r.color.toFixed(2).replace('.',',')+'.';
  if(r.hitch!=null)el('stat').textContent+=' Максимальный зазор на конце сцепки за цикл составил '+r.hitch.toFixed(2).replace('.',',')+' пикселя исходного изображения.';
  el('note').textContent=i===0?'Чтобы проверить лук, по очереди выберите «Возница» и «Без возницы». Вся дуга должна оставаться с человеком. Участок у руки восстановлен по проекциям, оба конца сохранены из прошлой модели.':'В режиме «Рама и пол» убраны кузов, возница, колёса и лошади. Обратите внимание на форму открытой задней части и на крепление переднего борта.';
  paint()
}
switcher('units',units.map(r=>r.title),choose);
switcher('filter',modes.slice(1),i=>{mode=i+1;paint()});
switcher('jump',units[0].views.map(d=>'D'+num(d)),i=>{
  block=i;active('jump',i);rotate(units[unit].views[i]);film.currentTime=i*3;film.play().catch(()=>{})
});
el('shadow').onclick=()=>{shadow=!shadow;el('shadow').setAttribute('aria-pressed',shadow);paint()};
el('zoom').onclick=()=>{zoom=!zoom;el('zoom').setAttribute('aria-pressed',zoom);paint()};
el('dial').oninput=e=>rotate(+e.target.value);el('back').onclick=()=>rotate(direction-1);el('next').onclick=()=>rotate(direction+1);
for(const c of document.querySelectorAll('canvas')){
  let base=null;
  c.onpointerdown=e=>{base=[e.clientX,direction];c.setPointerCapture(e.pointerId)};
  c.onpointermove=e=>{if(base)rotate(base[1]+Math.round((e.clientX-base[0])/14))};
  c.onlostpointercapture=()=>base=null
}
el('repeat').onclick=()=>{loop=!loop;el('repeat').setAttribute('aria-pressed',loop)};
el('slow').onclick=()=>{film.playbackRate=film.playbackRate===1 ? 0.5 : 1;el('slow').setAttribute('aria-pressed',film.playbackRate===.5)};
function sync(){
  if(!film.paused){
    if(loop&&film.currentTime>=(block+1)*3-.012)film.currentTime=block*3;
    if(!loop){block=Math.min(7,Math.floor(film.currentTime/3));active('jump',block)}
  }
}
film.onseeking=()=>{block=Math.min(7,Math.floor(film.currentTime/3));active('jump',block)};
film.onended=()=>{if(loop){film.currentTime=block*3;film.play().catch(()=>{})}};
film.ontimeupdate=sync;
if('requestVideoFrameCallback' in film){function tick(){sync();film.requestVideoFrameCallback(tick)}tick()}
choose(0);
</script></body></html>"""


def view_record(name,title,dest,verification,still):
    if (verification["parts"]["source"]!=still["source"] or
            set(still["files"])!={f"turn{i}.webp" for i in range(len(MODES)-1)} or
            still["phase"]!=PHASE):raise ValueError("Wrong set of views")
    for file,digest in {**verification["files"],**still["files"]}.items():
        if sha(dest/file)!=digest:raise ValueError(f"{name}/{file} changed")
    errors=json.loads((dest/"errors.json").read_bytes())
    if (errors["source"]!=still["source"] or errors["phase"]!=PHASE or errors["frames"]!=45
            or errors["assembly"]!=verification["parts"]["output"] or errors["image"]!=sha(dest/"turn7.webp")
            or [r["direction"] for r in errors["views"]]!=list(range(32))):
        raise ValueError("Check error maps")
    names={"Wooden frame":"деревянная рама","Wooden floor":"настил","Driver":"возница с предметом в руке",
           "Painted box":"окрашенный кузов","Wheel.R rim":"правое колесо","Wheel.L rim":"левое колесо",
           "Horse":"лошадь","Hubs":"пара ступиц","Handrail":"поручень","Trim":"отделка",
           "Supports":"боковые стойки","Front stays":"передние опоры","Drawbar":"дышло","Hitch":"сцепка","Horse.L":"левая лошадь","Horse.R":"правая лошадь"}
    details=[]
    for row in errors["views"]:
        k=int(np.argmax(row["excess"]))
        details.append(dict(score=row["mean"],missing=round(row["missing"]/45),extra=round(sum(row["excess"])/45),
                            part=names[errors["parts"][k]],top=round(row["excess"][k]/45)))
    for file in [*still["files"],"turn7.webp"]:
        with Image.open(dest/file) as im:
            im.load()
            if im.size!=(8*still["tiles"],4*still["tiles"]):raise ValueError(file)
    rec=verification["assembly"]
    from refine_cabin_review import projection
    src=output_folder(verification["source"],name)
    source=json.loads((src/"report.json").read_bytes())["registration"]
    cam=np.asarray(source["anchor"])-(source["size"]-still["tiles"])//2
    pivot=[0.,37.,132.] if name=="chariot_archer" else [0.,55.,135.]
    focus=[]
    for d in range(32):
        pos=(np.asarray(pivot)@projection(d*11.25,30).T)[:2]+cam
        focus.append([*np.rint(pos-124.).clip(0,still["tiles"]-248).astype(int).tolist(),248])
    return dict(name=name,title=title,focus=focus,errors=details,views=verification["views"],nodes=len(rec["nodes"]),
        previous=verification["previous"]["mean"],now=verification["current"]["mean"],
        oldColor=verification["previous"]["rgb_mae"],color=verification["current"]["rgb_mae"],gap=rec["minimum"],
        hitch=rec.get("hitch_max_px"),size=still["tiles"])


def gallery(out):
    directory=output_folder(out,"chariot").parent
    records=[]
    for name,title in UNITS.items():
        dest=directory/name
        verification=json.loads((dest/"verified.json").read_bytes())
        still=json.loads((dest/"stills.json").read_bytes())
        records.append(view_record(name,title,dest,verification,still))
    overview=""
    if (directory/"overview.json").is_file():
        video=json.loads((directory/"overview.json").read_bytes())
        if set(video["files"])!={"overview.mp4","overview.png"} or video["period"]!=45:
            raise ValueError("Invalid overview files")
        for file,digest in video["files"].items():
            if sha(directory/file)!=digest:raise ValueError(f"{file} changed")
        for record in records:
            name=record["name"]
            proof=json.loads((directory/name/"parts.json").read_bytes())
            if video["sources"][name]!=[proof["source"],proof["output"]] or video["views"]!=record["views"]:
                raise ValueError("Overview from another assembly")
        overview='<a href="overview.mp4">Все три в движении</a>'
    if (directory/"detail.json").is_file():
        close=json.loads((directory/"detail.json").read_bytes())
        proof=json.loads((directory/"chariot_archer"/"verified.json").read_bytes())
        shell=close.get("focus","trace")=="coach"
        origin=proof["structure"]["finish" if shell else "trace"]
        if (close["sources"]!=[origin["source"],proof["motion"]["glb"]]
                or close["period"]!=45 or close["frames"]!=720 or set(close["views"])!=set(proof["views"])
                or not {"detail.mp4","comparison.json"}<=set(close["files"])):
            raise ValueError("Check close-up sources")
        for file,digest in close["files"].items():
            if sha(directory/file)!=digest:raise ValueError(f"{file} changed")
        label="Рама, кузов и колёса" if shell else "Тетива в движении"
        overview+=f'<a href="detail.mp4">{label}</a>'
    if (directory/"stance.json").is_file():
        pose=json.loads((directory/"stance.json").read_bytes())
        proof=json.loads((directory/"chariot_archer"/"verified.json").read_bytes())
        reference=proof["structure"]["finish"]["stance"]["source"]
        if (pose["sources"]!=[reference,proof["motion"]["glb"]] or pose["period"]!=45
                or pose["views"]!=[24,25,26,27,28,21,22,23] or pose["frames"]!=720
                or set(pose["files"])!={"stance.mp4","stance.png","stance.csv"}):
            raise ValueError("Check stance video")
        for file,digest in pose["files"].items():
            if sha(directory/file)!=digest:raise ValueError(f"{file} changed")
        means=np.asarray(pose["values"],float)
        if means.shape!=(8,2) or not np.allclose(means.mean(0),pose["means"]):
            raise ValueError("Check stance measurements")
        overview+='<a href="stance.mp4">Возница крупным планом</a>'
    if (directory/"wheels.json").is_file():
        wheels=json.loads((directory/"wheels.json").read_bytes())
        proof=json.loads((directory/"chariot_archer"/"verified.json").read_bytes())
        if (wheels["source"]!=proof["motion"]["glb"] or wheels["image"]!=sha(directory/"wheels.png")
                or wheels["frames"]!=6 or len(wheels["shots"])!=len(wheels["changed_pixels"])
                or len(wheels["shots"])!=3 or min(wheels["changed_pixels"])<100):
            raise ValueError("Check lighting demonstration")
        overview+='<a href="wheels.png">Колёса в Blender</a>'
    if (directory/"angles.json").is_file():
        angles=json.loads((directory/"angles.json").read_bytes())
        proof=json.loads((directory/"chariot_archer"/"verified.json").read_bytes())
        if (angles["sources"]!=[proof["structure"]["finish"]["source"],proof["motion"]["glb"]]
                or angles["frames"]!=2880 or angles["views"]!=32 or angles["period"]!=45
                or set(angles["files"])!={"angles.mp4","angles.csv"}):
            raise ValueError("Check full video")
        for file,digest in angles["files"].items():
            if sha(directory/file)!=digest:raise ValueError(f"{file} changed")
        values=np.asarray(angles["values"],float)
        if (values.shape!=(32,45,2,3) or not np.isfinite(values).all()
                or abs(values[:,:,1,0].mean()-proof["current"]["mean"])>1.e-7
                or abs(values[:,:,0,0].mean()-proof["previous"]["mean"])>1.e-7):
            raise ValueError("Check frame metrics")
        template=Path(__file__).with_name("cart_angles.html").read_text(encoding="utf-8")
        page=template.replace("%%SCORES%%",json.dumps(values.tolist(),separators=(",",":")))
        (directory/"angles.html").write_text(page,encoding="utf-8")
        overview+='<a href="angles.html">Лучник · 32 ракурса</a>'
    text=HTML.replace("%%OVERVIEW%%",overview).replace("%%UNITS%%",json.dumps(records,ensure_ascii=False)).replace("%%MODES%%",json.dumps(MODES,ensure_ascii=False))
    (directory/"index.html").write_text(text,encoding="utf-8")
    print(directory/"index.html",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("cases",nargs="*",help="version/name")
    parser.add_argument("--index",action="store_true")
    args=parser.parse_args()
    throttle(1)
    for case in args.cases:
        version,name=case.split("/")
        if name not in UNITS:raise ValueError("Check chariot")
        stills(name,version,args.output)
    if args.index:gallery(args.output)