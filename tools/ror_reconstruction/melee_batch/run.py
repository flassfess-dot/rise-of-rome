"""Rebuild one isolated revision, verify hashes and geometry, or refresh its local review."""
from pathlib import Path
import argparse
import os
import re
import sys
import json
import shutil
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import melee_io as io

BASE={
    'chariot':('53ed7f9b733e0eaf7d02d923b7c64f119ef9586a991666894c8160e7d111b36b',
               '918409bb63ebee68a925096c7bbb26af32b8b16940c66eb35dad6aaa9d0eeac6'),
    'scythed_chariot':('3b4db78d302985d3452921ecd6aba0ea4f956ef015224eba9dc5fab97483d75e',
                       '9677273be2e9ab802f17d47d4711b0ac6328a7a62bb4a5fc6069e67729d297c0')
}

def require(ok,desc):
    if not ok:raise ValueError(desc)

def read(p):return json.loads(p.read_bytes())

def verify_video(folder,stem,digest=None):
    info=read(folder/(stem+'.json'))
    require(io.sha(folder/(stem+'.mp4'))==info['sha'],stem+' changed')
    if digest is not None:require(info['candidate']==digest,stem+' stale')
    require(int(info['info']['nb_read_frames'])==60*len(info['chapters']),stem+' frames')
    if stem=='all32':
        require([v['view'] for v in info['chapters']]==list(range(32)),stem+' incomplete orbit')
    return info['chapters']

def verify():
    all_chapters=verify_video(io.dest,'compare')
    rr=[]
    for n in io.names:
        root=io.dest/n
        d=root/'final'
        original,prompts=BASE[n]
        require(io.sha(io.source(n))==original,n+' baseline changed')
        require(io.sha(root/'weapon.npz')==prompts,n+' proposals changed')
        selection=read(root/'selection.json')
        require(len(selection)==2 and all(r['useful_views']==32 and r['coverage']>.80 for r in selection),n+' poor support')
        q=read(d/'quality.json')
        v=read(d/'report.json')
        a=read(d/'audit.json')
        m=read(d/'modules.json')
        digest=io.sha(d/'assembly.glb')
        require(q['source']==original and q['target']==v['hash']==a['sha']==m['source']==digest,n+' stale report')
        require(a['samples']==720 and v['steps']==16 and len(v['blender_keys'])==45,n+' incomplete playback')
        require(not any(v['blender_keys']) and not v['rest_pairs'] and not a['intersections'] and
                np.load(d/'collisions.npy').shape==(0,3),n+' surface crossings')
        require(v['armatures']==3 and v['loop']<1.e-5 and max(v['replay'].values())<1.e-5,n+' replay')
        require(q['projections']==1440 and set(m['modules'])=={'driver','team','cart'},n+' coverage')
        for label,info in m['modules'].items():
            require(io.sha(d/(label+'.glb'))==info['sha'] and info['keys']==45,label+' changed')
        for key in ['validation','team','driver','cart']:
            issues=read(d/(key+'.json'))['issues']
            require(not issues['numErrors'] and not issues['numWarnings'],n+' '+key+' glTF')
        parts=v['meshes']
        required={'Driver','Spear','Painted box','Wooden floor','Wooden frame','Wheel.L rim','Wheel.R rim','Hitch'}
        required.update({'Horse','Shafts','Hubs','Harness pin.L','Harness pin.R'} if n==io.names[0] else
                        {'Horse.L','Horse.R','Drawbar','Scythe.L','Scythe.R','Yoke','Yoke hook.L','Yoke hook.R'})
        require(required<=set(parts),n+' missing nodes')
        for key,row in parts.items():
            b=row['topology']
            require(not any(b[i] for i in ['boundary_edges','edges_over_two_faces','rest_area_under_1e-12_m2']),key+' topology')
            if key in ['Driver','Spear','Horse','Horse.L','Horse.R','Scythe.L','Scythe.R','Wheel.L rim','Wheel.R rim']:
                require(len(b['component_vertices'])==1,key+' disconnected')
        require({'Spear','Painted box','Wooden floor','Wheel.L rim','Wheel.R rim'}<=set(a['rigidity']),n+' rigidity missing')
        error=max(item['max_error'] for item in a['rigidity'].values())
        require(error<1.e-5,n+' rigid drift')
        for tag,hash0,k in [('original',original,0),('final',digest,1)]:
            data=np.load(root/tag/'scores.npz')
            x=data['values']
            require(x.shape==(32,45,2) and np.isfinite(x).all() and data['digest']==hash0,n+' scores')
            require(np.allclose(x.mean((0,1)),q['mean'][k]) and np.allclose(x.mean(1),q['by_view'][k]),n+' mean')
        for label,kind in [('worst','worst'),('worst_change','diff')]:
            view,key=q[label]
            for i in (-1,0,1):require((d/f'{kind}_D{view:02}_P{(key+i)%45+1:02}.png').is_file(),n+' missing neighbours')
        verify_video(d,'all32',digest)
        chapters=verify_video(d,'compare',digest)
        for c in chapters:rr.append(dict(c,unit=n,second=2*len(rr)))
        print(n,len(parts),'meshes, 720 poses, 1440 projections, max rigid drift [m]',error)
        print('  IoU, MAE',q['mean'])
    require(all_chapters==rr,'stale combined video')

def rebuild(cache):
    from melee_ref import seeds,overview
    from melee_evidence import gather
    import melee_build,melee_verify,melee_contacts,melee_modules,melee_scores,melee_sheet,melee_differences,melee_video
    db=io.discover(io.ASSETS)
    for n in io.names:
        original,proposals=BASE[n]
        require(io.sha(io.source(n))==original,n+' unknown source')
        d=io.dest/n
        d.mkdir()
        io.refs(n,db);overview(n);io.ranges(n);seeds(n)
        for part in ('Driver.npz','weapon-picks.npz'):
            with np.load(cache/n/part) as old,np.load(d/part) as new:
                require(set(old.files)==set(new.files) and all(np.array_equal(old[k],new[k]) for k in old.files),n+' mismatched prompts')
        require(io.sha(cache/n/'weapon.npz')==proposals,n+' mismatched masks')
        shutil.copyfile(cache/n/'weapon.npz',d/'weapon.npz')
        gather(n)
    for n in io.names:
        melee_build.process(n);melee_sheet.sheet(n,'final')
    melee_verify.run('original',16);melee_verify.run('final',16)
    melee_contacts.both('final')
    melee_scores.run('original');melee_scores.run()
    melee_modules.run()
    for n in io.names:melee_differences.views(n)
    melee_video.run();melee_video.run(full=True)

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--run',default='melee_v1538')
    args.add_argument('--rebuild',action='store_true')
    args.add_argument('--page',action='store_true')
    p=args.parse_args()
    require(re.fullmatch(r'melee_v1538(?:_[a-zA-Z0-9_-]+)?',p.run),'invalid run name')
    cache=io.dest
    io.dest=cache.parent/p.run
    if p.rebuild:
        io.dest.mkdir(exist_ok=False)
        rebuild(cache)
    verify()
    if p.page or p.rebuild:
        import melee_page
        melee_page.build()
