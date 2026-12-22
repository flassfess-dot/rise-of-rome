"""Blender reimport and whole-clip validation."""
import json
import numpy as np
from plate_solid import SHAPES,settings
from night_worker import BLENDER,sha
from rig_gltf import read_glb,accessor
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

def reload_one(name,steps=16):
    folder=settings(name).dest
    tree,raw=read_glb(folder/'walk.glb')
    ticks=accessor(tree,raw,tree['animations'][0]['samplers'][0]['input'])[:,0]
    with (folder/'blender.log').open('wb') as log:
        proc=subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','3',
                '--python-exit-code','1','--python',str(Path(__file__).with_name('reimport.py')),
                '--',str(Path(__file__).resolve().parent.parent),str(folder),
                str(len(ticks)-1),str(float(ticks[-1])*1000/(len(ticks)-1)),str(steps)],stdout=log,stderr=subprocess.STDOUT)
    if proc.returncode:
        print(name,(folder/'blender.log').read_text(encoding='utf-8',errors='replace')[-700:],flush=True)
        proc.check_returncode()
    r=json.loads((folder/'replay.json').read_text())
    print(name,r['topology'],r['loop_error_m'],r['corrective'],sum(r['keys']),flush=True)

def reimport(names=SHAPES):
    with ThreadPoolExecutor(3) as pool:list(pool.map(reload_one,names))

def export_one(name):
    import refine_shield_export as e
    cfg=settings(name)
    src=str(np.load(cfg.dest/'observed.npz')['sha'])
    e.build(cfg.path,cfg.dest,src)
    reload_one(name)

def update(names=SHAPES):
    from plate_audit import check
    with ThreadPoolExecutor(2) as pool:list(pool.map(export_one,names))
    check(names)


def native_one(name):
    folder=settings(name).dest
    src=Path(__file__).resolve().parent.parent
    meta=json.loads((folder/'geometry.json').read_text())
    if meta['candidate']!=sha(folder/'walk.glb'):raise ValueError('Candidate changed')
    tmp=folder/'inspection'
    tmp.mkdir(exist_ok=True)
    import shutil
    for key in ['walk.glb','correction.npz']:shutil.copyfile(folder/key,tmp/key)
    with (folder/'full-check.log').open('wb') as log:
        proc=subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','3',
                '--python-exit-code','1','--python',str(src/'night_check.py'),
                '--',str(tmp),str(len(meta['keys'])),str(meta['dt']),'16'],stdout=log,stderr=subprocess.STDOUT)
    if proc.returncode:
        print(name,(folder/'full-check.log').read_text(encoding='utf-8',errors='replace')[-700:],flush=True)
        proc.check_returncode()
    report=json.loads((tmp/'geometry.json').read_text())
    if sha(tmp/'walk.glb')!=meta['candidate']:raise ValueError('GLB changed')
    report['candidate']=meta['candidate']
    (folder/'native.json').write_text(json.dumps(report,indent=2))
    print(name,sum(report['crossing_pairs']),[(i,j) for i,j in enumerate(report['crossing_pairs']) if j][:12],flush=True)

def native_checks(names=SHAPES):
    with ThreadPoolExecutor(3) as pool:list(pool.map(native_one,names))
