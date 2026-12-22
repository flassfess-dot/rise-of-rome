from melee_io import *
from night_worker import BLENDER
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys

def blender(n,tag='original',steps=16):
    path=source(n) if tag=='original' else dest/n/tag/'assembly.glb'
    d=dest/n/tag
    d.mkdir(exist_ok=True,parents=True)
    ed=Path(__file__).with_name('melee_blender.py')
    t,r=read_glb(path)
    dt=float(accessor(t,r,t['animations'][0]['samplers'][0]['input'])[-1,0])*1000/45
    with (d/'blender.log').open('wb') as log:
        proc=subprocess.run([str(BLENDER),'--background','--factory-startup','--threads','4','--python-exit-code','1',
            '--python',str(ed),'--',str(Path(sys.modules['rig_gltf'].__file__).parent),str(path),str(d),str(steps),str(dt)],stdout=log,stderr=subprocess.STDOUT)
    if proc.returncode:
        print(n,(d/'blender.log').read_text(encoding='utf-8',errors='replace')[-600:],flush=True)
        proc.check_returncode()
    report=json.loads((d/'report.json').read_text())
    scene=geom(path)
    a=np.load(d/'mesh.npz')['v'];q=np.load(d/'motion.npy',mmap_mode='r')
    diffs={}
    for item,label in report['meshes'].items():
        o=scene.items[item]
        sl=slice(label['i'],label['j'])
        delta,ix=cKDTree(o.v).query(a[sl])
        diffs[item]=float(np.max(np.linalg.norm(q[::steps,sl]-o.q[:,ix],axis=2)))
    report.update(hash=sha(path),replay=diffs)
    (d/'report.json').write_text(json.dumps(report,indent=2))
    print(n,report['loop'],sum(report['blender_keys']),report['rest_pairs'],max(diffs.values()),flush=True)
    if max(diffs.values())>1.e-4:print(diffs,flush=True)
def run(tag='original',steps=16):
    with ThreadPoolExecutor(2) as pool:list(pool.map(lambda n:blender(n,tag,steps),names))
