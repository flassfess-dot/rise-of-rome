"""Reproduce the five shield experiments or check a completed batch offline."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

# These profiles and per-seam driver fixes are only calibrated for these files.
BASES={
    "broadsword":"e3dccd170e66a3df4c45c60c6e61273fca37c858f8c6d6f6244fd7b89209b74d",
    "hoplite":"0bf9144f3b06fa781f4b76036f561284394533a2d7c66dbe93124616e4651feb",
    "phalanx":"f09749eaa925426df82d19d0fdbc7c3b0713b6054f2e6503dd5ff64987fc83af",
    "slinger":"4327ee48e2fbf4a4f97cbf4f0e9272b66cda33b2e245e94d624c6ada8500dad1",
    "heavy_cavalry":"2f3e16518e35b1845f6123e6d95bfa05f54ccbd8f4c6337d8d7bc14bea2a7e36",
}
SPANS={"broadsword":.22,"hoplite":.22,"phalanx":.315,"slinger":.266,"heavy_cavalry":.315}


def confirm_inputs():
    from watchmesh import sha,SRC
    for name,digest in BASES.items():
        if sha(SRC/name/'walk.glb')!=digest:raise ValueError('Different baseline '+name)


def load_masks(folder):
    """Reuse the local P3-SAM run only if vertex, face and prompt order match exactly."""
    from watchmesh import prepare,sha
    cache=folder.parent/'parts_v1537'
    for name in BASES:
        prepare(name)
        src,dest=cache/name,folder/name
        for key in ('mesh.npz','picks.npz'):
            with np.load(src/key) as old,np.load(dest/key) as new:
                if set(old.files)!=set(new.files) or not all(np.array_equal(old[k],new[k]) for k in old.files):
                    raise ValueError(f'P3-SAM input mismatch for {name} {key}')
        last=json.loads((src/'selection.json').read_text())
        if last['input']!=BASES[name] or last['source']!=sha(src/'p3.npz'):
            raise ValueError(f'Stale proposals for {name}')
        shutil.copyfile(src/'p3.npz',dest/'p3.npz')


def rebuild(folder):
    from watchmesh import discover,ASSETS,observe
    from plate_rank import evidence,choose
    from plate_solid import make
    from plate_motion import solve
    import plate_relax
    import plate_preserve
    from plate_color import bake
    from verify_batch import update,native_checks
    from plate_finish import finish
    from plate_score import measure
    from plate_movie import video,combine
    from plate_boards import boards
    from catalog import inventory

    load_masks(folder)
    db=discover(ASSETS)
    for n in BASES:
        observe(n,db)
        evidence(n)
        choose(n)
        make(n)
        np.savez(folder/n/'posed.npz',**solve(n,SPANS[n]))
    for steps in (3,16):plate_relax.run(BASES,steps)
    for n in BASES:
        if n!='broadsword':plate_preserve.drivers(n,reset=True)
    for steps in (4,16):plate_relax.run(['phalanx'],steps)
    for n in BASES:bake(n)
    pending=list(BASES)
    for trial in range(4):
        update(pending)
        pending=[n for n in pending if len(np.load(folder/n/'collisions.npy'))]
        if not pending:break
        if trial==3:raise ValueError('Unresolved intersections '+str(pending))
        finish(pending)
    # Revisit the narrow shin after the first collision-free export. Preserve the
    # already validated wrist, front plate and timing throughout the correction.
    from restore_leg import restore
    leg=folder/'phalanx'
    data=dict(np.load(leg/'posed.npz'))
    part=np.load(leg/'parts.npz')
    data['q']=restore(data['q'],part['v'],int(part['split']))
    np.savez(leg/'posed.npz',**data)
    for steps in (4,16):plate_relax.run(['phalanx'],steps)
    for trial in range(4):
        update(['phalanx'])
        if not len(np.load(leg/'collisions.npy')):break
        if trial==3:raise ValueError('Contact at the greave')
        finish(['phalanx'])
    native_checks(BASES)
    for n in BASES:
        measure(n)
        video(n)
        video(n,True)
    combine()
    boards()
    inventory()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check-only',action='store_true',help='Check the reports and input, output and video hashes')
    mode.add_argument('--rebuild',action='store_true',help='Replay the saved neural proposals into a fresh run')
    mode.add_argument('--review',action='store_true',help='Verify and regenerate the local review')
    parser.add_argument('--run',default='parts_v1537',help='Folder name starting with parts_v1537')
    args=parser.parse_args()
    os.environ['ROR_PARTS_RUN']=args.run
    from watchmesh import ROOT5
    import plate_report
    confirm_inputs()
    if args.rebuild:
        ROOT5.mkdir(parents=True,exist_ok=False)
        rebuild(ROOT5)
    plate_report.write_review(check_only=args.check_only)
    print(ROOT5)


if __name__=='__main__':
    main()
