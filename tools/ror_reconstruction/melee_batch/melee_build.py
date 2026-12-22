from melee_writer import Writer
from melee_parts import *
from melee_hardware import chassis,harness
from melee_team import horse_textures,riders

def process(n,stage='final'):
    s=geom(source(n))
    w=Writer(s)
    slot=w.material('Fittings',*palette())
    rig=tracking(n,w)
    driver(n,w,rig,riders(n,w))
    spear(w,s.items['Driver'],n,slot,rig)
    chassis(n,w,slot)
    horse_textures(n,w)
    harness(n,w,slot)
    from melee_paint import cart_maps
    cart,pbr=cart_maps(n,s,np.load(dest/n/'support.npz'))
    w.image(cart,1)
    w.image(pbr,2)
    path=w.finish(dest/n/stage)
    print(path,flush=True)
    from melee_review import horse_review
    horse_review(n,stage)
    from melee_preview import overview
    overview(n,stage+'/assembly.glb')
