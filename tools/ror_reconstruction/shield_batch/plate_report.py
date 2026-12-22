"""Publish a local review and cross-check provenance. Never replace the baseline."""
import csv,json
from html import escape
from pathlib import Path
from night_worker import sha
from plate_movie import NAMES,ROOT5
from plate_solid import settings
from watchmesh import SRC
from rig_gltf import read_glb,accessor
import numpy as np

def load(d,name):
    return json.loads((d/(name+'.json')).read_text(encoding='utf-8-sig'))

def check_mask(folder,selection):
    """Repeat the actual 32-view ranking and join it to the recorded proposals."""
    from refine_parts_gate import gate_masks
    from refine_shield_rank import rank_masks
    with np.load(folder/'chosen.npz') as data,np.load(folder/'p3.npz') as proposals:
        tp,fp,fn=[data[k] for k in ('tp','fp','fn')]
        result=gate_masks(tp,fp,fn)
        if any(selection[key]!=v for key,v in result.items()):
            raise ValueError(f'{folder.name} inconsistent mask score')
        scores=rank_masks(tp,fp,fn)
        winner=scores['winner']
        others=sorted(set(scores['leave_one_out'])-{winner})
        ids=[winner,*others]
        if ids!=selection['consensus'] or list(scores['leave_one_out']).count(winner)!=selection['jackknife']:
            raise ValueError(f'{folder.name} incorrect mask stability')
        raw=proposals['masks']
        masks=raw.reshape(-1,raw.shape[-1])[ids]
        if (not np.array_equal(np.logical_and.reduce(masks),data['raw']) or
            (data['tracked']&~data['raw']).any() or int(data['tracked'].sum())!=selection['tracked']):
            raise ValueError(f'{folder.name} mask changed')
        if others and (masks[0]&masks[1]).sum()<.90*(masks[0]|masks[1]).sum():
            raise ValueError(f'{folder.name} unstable segmentation')


def grade(n):
    cfg=settings(n)
    d=cfg.dest
    old,new=sha(cfg.path),sha(d/'walk.glb')
    s,q,g,v=[load(d,key) for key in ('selection','quality','geometry','validation')]
    a=load(d,'native')
    nkeys=len(g['keys'])
    check_mask(d,s)
    if not (old==s['input']==g['source']==q['source'] and new==g['candidate']==a['candidate']==q['target']):
        raise ValueError(f'{n} mismatched input or output')
    if not (s['source']==sha(d/'p3.npz') and q['frames']==s['observations']==nkeys*32 and
            s['proposals']==27 and s['views']>=8 and s['score']>=.5):
        raise ValueError(f'{n} missing observations or stale P3-SAM output')
    if not s['eligible'] and not (n=='phalanx' and len(s['consensus'])==2 and s['jackknife']==28):
        raise ValueError(f'{n} unconfirmed mask')
    if g['shield_crossings'] or g['shield_rigid_error_m']>1.e-5 or g['grip_deviation_m']>.001:
        raise ValueError(f'{n} shield or grip drift')
    for replay in (g,a):
        topo=replay['topology']
        if (len(topo['component_vertices'])!=2 or topo['boundary_edges'] or topo['edges_over_two_faces'] or
            topo['rest_area_under_1e-12_m2'] or topo['rest_crossing_pairs'] or replay['loop_error_m']>1.e-5 or
            len(replay['crossing_pairs'])!=nkeys*16 or any(replay['crossing_pairs']) or
            replay['corrective']['frames']!=nkeys*16+1):
            raise ValueError(f'{n} topology or motion regression')
    if v['issues']['numErrors'] or v['issues']['numWarnings']:raise ValueError(n+' glTF')
    for key,count in [('compare',7),('all32',32)]:
        meta=load(d,key)
        if (meta['candidate']!=new or meta['source']!=old or meta['sha']!=sha(d/meta['video']) or
            int(meta['info']['nb_read_frames'])!=count*60 or len(meta['chapters'])!=count):
            raise ValueError(n+' stale video '+key)
        if key=='all32' and [r['view'] for r in meta['chapters']]!=list(range(32)):
            raise ValueError(n+' missing angle')
    t0,b0=read_glb(cfg.path)
    t1,b1=read_glb(d/'walk.glb')
    def times(t,b):
        return accessor(t,b,t['animations'][0]['samplers'][0]['input'])
    if not np.array_equal(times(t0,b0),times(t1,b1)):raise ValueError('Timing changed '+n)
    if not (d/'mask-cameras.png').is_file():raise ValueError('Missing mask board')
    return dict(unit=n,name=NAMES[n],phases=nkeys,view_frames=nkeys*32,tests=nkeys*16,stable=s['jackknife'],
                before=q['full_mean'][0][0]*100,after=q['full_mean'][1][0]*100,
                delta=100*(q['full_mean'][1][0]-q['full_mean'][0][0]),
                error_before=q['full_mean'][0][1],error_after=q['full_mean'][1][1],
                worst=q['worst_change'],source=old,proposed=new)

NOTES={'broadsword':'Убрана перемычка от доспеха к щиту. Обратите внимание на край наплечника.',
       'hoplite':'Овальный щит и рукоять. На виде сбоку локоть ниже, чем на спрайте.',
       'phalanx':'Взята общая часть двух масок. Стоит проверить плечо и сгиб колена со стороны щита.',
       'slinger':'Сохранена кисть. Деревянный щит расположен на предплечье и получил две внутренние скобы.',
       'heavy_cavalry':'Щит отделён от коня и всадника. На виде сзади остаётся отличие угла предплечья.'}

def status(n):
    if n in NAMES:return 'Новая версия для просмотра'
    if n=='longsword':return 'Предыдущий опыт со щитом'
    if n in ('chariot','scythed_chariot','chariot_archer'):return 'Раздельная сборка колесницы, коня и возницы из прежней серии'
    if n in ('bowman','improved_bowman','composite_bowman'):return 'Тетива выделена в прежней серии'
    if n in ('villager_default','priest'):return 'Одежда доработана ранее'
    if n in ('horse_archer','elephant_archer'):return 'Лучник верхом. Тонкие детали требуют отдельной проверки'
    if n=='shortsword':return 'На исходных кадрах щита нет'
    return 'Без новой обработки'

def write_review(check_only=False):
    rows=[grade(n) for n in NAMES]
    clip=load(ROOT5,'compare')
    if (clip['sha']!=sha(ROOT5/'compare.mp4') or len(clip['chapters'])!=35 or
        int(clip['info']['nb_read_frames'])!=2100 or
        [c['unit'] for c in clip['chapters']]!=[n for n in NAMES for _ in range(7)]):
        raise ValueError('Combined video')
    if not (ROOT5/'inspection.png').is_file():raise ValueError('Missing gallery')
    if check_only:
        if load(ROOT5,'summary')!=rows or not all((ROOT5/f).is_file() for f in ('index.html','summary.csv','all.png')):
            raise ValueError('Stale summary')
        print('Verified',len(rows),'models,',sum(r['view_frames'] for r in rows),'registered frames,',sum(r['tests'] for r in rows),'samples')
        return
    (ROOT5/'summary.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    with (ROOT5/'summary.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream,delimiter=';')
        writer.writerow(['Юнит','Код','Фаз','Кадров в 32 видах','Проверок движения','Устойчивость из 32',
                         'IoU до, %','IoU после, %','Изменение, п. п.','Ошибка RGB до','Ошибка RGB после','Видео','Модель'])
        for r in rows:
            n=r['unit']
            writer.writerow([r['name'],n,r['phases'],r['view_frames'],r['tests'],r['stable'],
               *(f"{r[k]:.3f}".replace('.',',') for k in ('before','after','delta','error_before','error_after')),
               n+'/all32.mp4',n+'/walk.glb'])
    page=['''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Щиты пяти юнитов в движении</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;background:#0d1722;color:#edf2f7;max-width:1180px;padding:3vw;font:17px/1.5 "Segoe UI",sans-serif}h1{font-size:clamp(32px,5vw,57px);line-height:1.04;margin:16px 0}h2{font-size:27px;margin:42px 0 10px}p{color:#c1d0e0;max-width:870px}a,b{color:#76e3c9}a{text-underline-offset:4px}small{color:#a6bdd1}video,img{width:100%;display:block;border-radius:12px;background:#132638}video{aspect-ratio:16/9}section{overflow:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:10px 12px;border-bottom:1px solid #334455}th{font-size:14px;color:#a6bdd1}td:last-child{white-space:nowrap}nav{display:flex;gap:22px;flex-wrap:wrap;margin:15px 0}details{margin:1em 0}summary{cursor:pointer;color:#76e3c9}.loss{color:#ffcb88}article{border-top:1px solid #364555;margin:28px 0}article h2{margin-top:20px}article p{margin:7px 0}
</style>
<main><small>РЕКОНСТРУКЦИЯ 3D　/　ХОДЬБА　/　32 РАКУРСА</small>
<h1>Пять щитов в движении</h1>
<p>Слева игровой спрайт, в центре прежняя модель, справа новая. На каждом ракурсе показан полный шаг за две секунды. В самих GLB сохранён исходный темп. Новые версии лежат отдельно.</p>
<video id="film" controls preload="metadata" playsinline src="compare.mp4"></video><nav>''']
    for i,r in enumerate(rows):
        page.append(f'<a href="compare.mp4#t={14*i}" onclick="const f=document.getElementById(\'film\');f.currentTime={14*i};f.play();return false">{14*i//60}:{14*i%60:02}　{r["name"]}</a>')
    page.append('''</nav><h2>Проверка формы</h2><p>На всех пяти моделях щит с креплением образует отдельную замкнутую поверхность. При проверке в Blender на 16 отсчётах каждой фазы пересечений не обнаружено. Эта проверка дискретна.</p>
<p>IoU показывает, насколько совпали силуэты спрайта и рендера в среднем по всем кадрам. У щитов появились просветы, а реконструированная форма рук местами расходится с оригиналом. В выборке нет ручной разметки скрытых поверхностей.</p>
<section><table><thead><tr><th>Модель</th><th>Фаз</th><th>Кадров</th><th>IoU до</th><th>IoU после</th><th>Изменение</th></tr></thead><tbody>''')
    for r in rows:
        page.append(f'<tr><td><a href="#{r["unit"]}">{r["name"]}</a></td><td>{r["phases"]}</td><td>{r["view_frames"]}</td><td>{r["before"]:.2f}%</td><td>{r["after"]:.2f}%</td><td class="loss">{r["delta"]:+.2f} п. п.</td></tr>')
    page.append('''</tbody></table></section><nav><a href="summary.csv">Сводка CSV</a><a href="inspection.png">Геометрия крупно</a><a href="#catalog">Каталог 45 моделей</a></nav>
<a href="inspection.png"><img alt="Этапы отделения щита и обратная сторона" src="inspection.png"></a><h2>Сравнения по юнитам</h2>
<p>Для каждого юнита P3-SAM предложил 27 масок. Устойчивость показывает, в скольких проверках с исключением одного ракурса победила та же маска. Геометрия скрытых поверхностей, внутреннее крепление и цвет под щитом восстановлены приблизительно по индивидуальным шаблонам.</p>''')
    for r in rows:
        n=r['unit']
        w,k=r['worst']
        page.append(f'<article id="{n}"><h2>{r["name"]}</h2><p>{NOTES[n]}</p><small>Устойчивость выбора {r["stable"]}/32　·　Проверено {r["tests"]} поз</small><nav>')
        for file,label in [('compare.mp4','Краткое сравнение'),('all32.mp4','Все 32 ракурса'),('walk.glb','Модель GLB'),('mask-cameras.png','Маска движения'),(f'D{w:02}_P{k+1:02}.png','Худшая фаза у щита'),('native.json','Blender')]:
            if not (ROOT5/n/file).is_file():raise ValueError(n+file)
            page.append(f'<a href="{n}/{file}">{label}</a>')
        if n=='phalanx' and (ROOT5/n/'knee_compare.png').exists():
            page.append('<a href="phalanx/knee_compare.png">Сравнение колена</a>')
            if (ROOT5/n/'before_knee'/'walk.glb').is_file():
                page.append('<a href="phalanx/before_knee/walk.glb">Версия до правки колена</a>')
        page.append('</nav></article>')
    page.append('''<h2 id="catalog">Какие модели вошли в проверку</h2><p>Исходный каталог содержит 45 вариантов ходьбы, включая животных и варианты крестьян с грузом. В список входят пять новых версий и предыдущий мечник. Остальные строки относятся к прежней сборке и не означают, что проверена анатомия каждого юнита.</p>
<details><summary>Открыть список и ссылки на исходные сравнения</summary><section><table><tr><th>Название</th><th>Статус</th><th>Исходные файлы</th></tr>''')
    inv=load(ROOT5,'inventory')
    records=list(csv.DictReader((SRC.parent/'audit.csv').open(encoding='utf-8-sig'),delimiter=';'))
    if len(inv)!=45 or set(inv)!={r['Код'] for r in records}:raise ValueError('List changed')
    for item in sorted(records,key=lambda item:item['Модель']):
        n=item['Код']
        glb=SRC.parent/item['GLB']
        video=SRC.parent/item['Видео']
        if inv[n]['path']!=glb.name or not video.is_file() or inv[n]['sha']!=sha(glb):raise ValueError(n)
        link='../textures_v1530/review/'
        extra=f' · <a href="#{n}">Новая</a>' if n in NAMES else ''
        if n=='longsword' and (ROOT5.parent/'shield_v1536/longsword/compare.mp4').is_file():extra=' · <a href="../shield_v1536/longsword/compare.mp4">Со щитом</a>'
        page.append(f'<tr><td>{escape(item["Модель"])}</td><td>{status(n)}</td><td><a href="{link+item["Видео"]}">Видео</a> · <a href="{link+item["GLB"]}">GLB</a>{extra}</td></tr>')
    page.append('</table></section></details><a href="all.png">Все исходные спрайты</a></main></html>')
    (ROOT5/'index.html').write_text('\n'.join(page),encoding='utf-8')
    print([(r['unit'],r['phases'],round(r['after'],2)) for r in rows],flush=True)

if __name__=='__main__':write_review()
