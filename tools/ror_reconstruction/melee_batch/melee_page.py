"""An offline review of the exported meshes, including the worst registered views."""
from melee_io import *
from melee_video import NAMES,TITLES
import csv

def load(path):return json.loads(path.read_bytes())

def build():
    data=[]
    with (dest/'directions.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['unit','direction','phase','before_IoU','after_IoU','before_rgb_MAE','after_rgb_MAE'])
        for n in names:
            d=dest/n/'final'
            old=np.load(dest/n/'original'/'scores.npz')['values']
            new=np.load(d/'scores.npz')['values']
            for b in range(32):
                for k in range(45):writer.writerow([n,b,k+1,old[b,k,0],new[b,k,0],old[b,k,1],new[b,k,1]])
            q=load(d/'quality.json')
            audit=load(d/'audit.json')
            files={p.stem:round(p.stat().st_size/1048576,1) for p in d.glob('*.glb')}
            data.append(dict(name=NAMES[n],key=n,files=files,mean=q['mean'],low=q['worst'],minimum=q['minimum'],
                            nodes=len(load(d/'report.json')['meshes']),samples=audit['samples'],
                            hits=audit['intersections'],intro=load(d/'compare.json')['chapters']))
    root=Template.replace('@DATA@',json.dumps(data,ensure_ascii=False)).replace('@TITLES@',json.dumps(TITLES,ensure_ascii=False))
    (dest/'index.html').write_text(root,encoding='utf-8')

Template="""<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Колесницы ближнего боя · 3D</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#e9f2f7;background:#0a131d;font:16px/1.5 system-ui,sans-serif}
main{width:min(1460px,96%);margin:24px auto 60px}header,.row,nav{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
header{justify-content:space-between;margin-bottom:18px}h1{font-size:clamp(23px,3vw,34px);line-height:1.15;letter-spacing:-.7px;margin:6px 0}
h2{font-size:19px;margin:6px 0 11px}p{margin:7px 0;color:#c0d0df}a{color:#77decd;text-underline-offset:3px}
small,.small{font-size:14px;color:#a8bed0}.tag{color:#77decd;font-size:13px;font-weight:650;letter-spacing:.11em}
button,.link{cursor:pointer;background:#1c2c3c;color:#dae9f4;border:1px solid #354c5c;border-radius:8px;font:inherit;
font-size:15px;padding:8px 13px;text-decoration:none}button:hover,.link:hover{border-color:#82e0d1}
button.on{color:#051d23;background:#74dbca;border-color:transparent;font-weight:650}
nav{margin-bottom:14px}.push{margin-left:auto}
.grid{display:grid;grid-template-columns: minmax(0,1fr) 302px;gap:15px}
video{display:block;width:100%;aspect-ratio:16/9;background:#0c1722;border-radius:10px}
.panel,aside,details{background:#101f2d;border:1px solid #283c4c;border-radius:12px;padding:15px;min-width:0}
#jump{display:flex;flex-flow:column;gap:4px;max-height:520px;overflow:auto;scrollbar-color:#466575 transparent}
#jump button{display:flex;justify-content:space-between;align-items:center;text-align:left;padding:7px 9px;border-radius:5px;font-size:14px}
#jump button span{font-variant-numeric:tabular-nums;opacity:.72}#jump.orbit{display:grid;grid-template-columns:repeat(4,1fr)}
#jump.orbit button{justify-content:center}.below{display:grid;grid-template-columns:1fr 1fr;gap:15px;margin-top:15px}
#links a{margin:4px 3px;display:inline-block}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{text-align:right;font-size:15px;padding:6px 4px;border-bottom:1px solid #293d4d}
th:first-child,td:first-child{text-align:left}td:last-child{color:#89decf}.ctrl{padding:9px 0 4px}
details{margin-top:14px}summary{cursor:pointer;font-weight:650}img{display:block;width:100%;max-width:1400px;margin:12px auto}
@media(max-width:980px){.grid,.below{grid-template-columns:1fr}#jump{max-height:220px}.push{margin-left:0}#jump.orbit{grid-template-columns:repeat(6,1fr)}}
@media(max-width:525px){#jump.orbit{grid-template-columns:repeat(4,1fr)}}
</style></head>
<body><main>
<header><div><div class="tag">RISE OF ROME &nbsp; / &nbsp; 3D &nbsp; / &nbsp; 1538</div><h1>Колесницы ближнего боя</h1></div>
<div class="row"><a class="link" href="compare.mp4">Оба экипажа · 1 мин 04 с</a><a class="link" href="directions.csv">Все замеры CSV</a></div></header>
<nav><button id="a">Колесница</button><button id="b">Серпоносная</button>
 <button class="push" id="intro">Обзор и детали</button><button id="orbit">32 ракурса</button></nav>
<div class="grid"><section><video id="film" controls muted loop playsinline preload="auto"></video>
<div class="row ctrl"><button id="prev" title="Предыдущая фаза">← Фаза</button><button id="next" title="Следующая фаза">Фаза →</button>
<button id="cycle">Повтор фрагмента</button><span class="push small" id="now"></span></div>
<p id="note"></p></section>
<aside><h2 id="heading">Фрагменты</h2><div id="jump"></div></aside></div>
<div class="below"><section class="panel"><h2>Проверка модели</h2>
<table><thead><tr><th>Среднее по 1440 проекциям</th><th>До</th><th>После</th></tr></thead><tbody id="metrics"></tbody></table>
<p class="small" id="qa"></p>
<p class="small">IoU измеряет перекрытие силуэтов. Ошибка RGB считается в общей видимой области по шкале от 0 до 255. Меньше означает ближе к спрайтам.</p>
</section>
<section class="panel"><h2>Модели с анимацией</h2><div id="links"></div>
<p class="small">Сборка и отдельные GLB используют общие координаты и 45 фаз. Скачанные части можно совместить по началу координат. В видео один цикл растянут до 2 секунд.</p>
<p id="details" class="small"></p></section></div>
<details><summary>Где силуэт расходится с оригиналом</summary><p id="low"></p><img id="heat" loading="lazy" alt="Различия двух версий со спрайтом"></details>
<details><summary>Четыре ракурса рядом</summary><p>Слева оригинальный спрайт, в центре предыдущая модель, справа текущая.</p>
<img id="sheet" loading="lazy" alt="Сопоставление трёх версий"></details>
</main><script>
const units=@DATA@,labels=@TITLES@,el=id=>document.getElementById(id),film=el('film');
let selected=0,all=false,chapter=0,replay=false;
const fmt=(x,n=2)=>x.toFixed(n).replace('.',','),pad=n=>String(n).padStart(2,'0');
function highlight(){
 const list=el('jump').children;
 Array.from(list).forEach((a,i)=>a.classList.toggle('on',i===chapter));
 if(list[chapter]&&list[chapter].offsetTop>el('jump').scrollTop+el('jump').clientHeight+el('jump').offsetTop-4)
     el('jump').scrollTop=list[chapter].offsetTop-el('jump').offsetTop-12;
 if(chapter===0)el('jump').scrollTop=0;
}
function seek(i,start=true){
 chapter=i;film.currentTime=i*2+.002;highlight();
 if(start)film.play().catch(()=>{});
}
function select(k,orbit,play){
 selected=k;all=orbit;chapter=0;const u=units[k],dir=u.key+'/final/';
 for(const [id,on] of [['a',k===0],['b',k===1],['intro',!all],['orbit',all]])el(id).classList.toggle('on',on);
 film.src=dir+(all?'all32':'compare')+'.mp4';
 el('heading').textContent=all?'Направление камеры':'Фрагменты';
 el('jump').replaceChildren();el('jump').classList.toggle('orbit',all);
 const views=all?Array.from({length:32},(_,i)=>({view:i})):u.intro;
 views.forEach((v,i)=>{
  const btn=document.createElement('button');btn.innerHTML=(all?'':'<b>'+labels[v.detail]+'</b>')+'<span>D'+pad(v.view)+'</span>';
  btn.onclick=()=>seek(i);el('jump').append(btn);
 });
 el('metrics').innerHTML=['Силуэт, IoU','Ошибка RGB'].map((m,i)=>'<tr><td>'+m+'</td>'+u.mean.map(r=>'<td>'+fmt(r[i]*(i===0?100:1))+(i===0?'%':'')+'</td>').join('')+'</tr>').join('');
 el('note').textContent=k?'Сравните по отдельности левого и правого коня. Убрана перемычка под животом, восстановлен ход задних ног. Положение скрытых ног выведено из шага одиночного коня.':'На крупном плане видны независимое копьё, захват кисти, оглобли и новый настил. Обратите внимание на внутреннюю поверхность бортов и обод.';
 el('qa').textContent=u.nodes+' объектов. В Blender проверено '+u.samples+' положений. Обнаружено пересечений поверхностей — '+u.hits+'.';
 el('links').innerHTML=[['assembly','Сборка'],['team',k?'Пара коней':'Конь'],['cart','Колесница'],['driver','Возница и копьё']].map(([id,t])=>'<a class="link" download="'+u.key+'_'+id+'.glb" href="'+dir+id+'.glb">'+t+' · '+fmt(u.files[id],1)+' МБ</a>').join('');
 el('details').innerHTML='<a href="'+dir+'quality.json">Сходство</a> · <a href="'+dir+'audit.json">Жёсткость и пересечения</a> · <a href="'+dir+'validation.json">Валидация GLB</a>';
 el('low').textContent='Минимум '+fmt(u.minimum*100)+'% в направлении D'+pad(u.low[0])+', фаза '+(u.low[1]+1)+' из 45. Цветом отмечены области расхождения.';
 el('heat').src=dir+'differences.png';el('sheet').src=u.key+'/final_actual.png';
 highlight();if(play)film.play().catch(()=>{});
}
function step(n){
 film.pause();const t=Math.max(0,Math.floor((film.currentTime-2*chapter)*30+.01));
 const index=Math.min(44,Math.ceil((t+1)*45/60)-1);
 const target=(index+n+45)%45;
 film.currentTime=2*chapter+(Math.floor(target*60/45)+.1)/30;
}
film.addEventListener('timeupdate',()=>{
 const ch=Math.min((all?32:units[selected].intro.length)-1,Math.floor(film.currentTime/2));
 if(ch!==chapter){
  if(replay&&!film.seeking){film.currentTime=chapter*2+.002;return;}
  chapter=ch;highlight();
 }
 const frame=Math.floor((film.currentTime-2*chapter)*30+.001);
 el('now').textContent='Фаза '+pad(Math.min(45,Math.ceil((frame+1)*45/60)))+' / 45';
});
el('a').onclick=()=>select(0,all,true);el('b').onclick=()=>select(1,all,true);
el('intro').onclick=()=>select(selected,false,true);el('orbit').onclick=()=>select(selected,true,true);
el('next').onclick=()=>step(1);el('prev').onclick=()=>step(-1);
el('cycle').onclick=()=>{replay=!replay;el('cycle').classList.toggle('on',replay);};
select(0,false,false);
</script></body></html>"""
