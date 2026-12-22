"""Compare every one of the 32 x 45 registered projections from the real GLBs."""
from melee_io import *
from night_review import similarity
from concurrent.futures import ThreadPoolExecutor

def measure(n,stage='final'):
    d=dest/n/stage
    path=source(n) if stage=='original' else d/'assembly.glb'
    ref=np.load(dest/n/'sprites.npy',mmap_mode='r')
    conf=load_views(n)
    scale,anchor,basis=[conf[k] for k in ('scale','anchor','basis')]
    lib=native(ROOT)
    o=combine(geom(path).items)
    def direction(i):
        b=basis[i]
        m=[]
        for k,pos in enumerate(o[0]):
            p=pos@b.T/scale
            p[:,:2]+=anchor
            tile=render(lib,p,*o[1:4],ref.shape[2])
            m.append(similarity(ref[i,k],tile))
        return m
    with ThreadPoolExecutor(5) as pool:area=np.array(list(pool.map(direction,range(32))))
    np.savez(d/'scores.npz',values=area,digest=sha(path))
    print(n,stage,area.mean((0,1)),flush=True)
    if stage=='original':return
    old=np.load(dest/n/'original'/'scores.npz')
    assert old['digest']==sha(source(n))
    pair=np.stack([old['values'],area])
    diff=pair[1,:,:,0]-pair[0,:,:,0]
    poor=np.unravel_index(diff.argmin(),diff.shape)
    low=np.unravel_index(area[:,:,0].argmin(),diff.shape)
    result=dict(source=sha(source(n)),target=sha(path),projections=1440,
        metrics=['silhouette_iou','rgb_mae_0_255'],order=['original_reconstruction','revised'],
        mean=pair.mean((1,2)).tolist(),by_view=pair.mean(2).tolist(),
        worst_change=list(map(int,poor)),delta_min=float(diff.min()),
        worst=list(map(int,low)),minimum=float(area[:,:,0].min()))
    print(n,stage,result['worst'],result['worst_change'],result['delta_min'],flush=True)
    (d/'quality.json').write_text(json.dumps(result,indent=2))

def run(stage='final'):
    for n in names:measure(n,stage)
