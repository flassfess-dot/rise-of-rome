"""Reproduce the 32-view longsword trial on the texture-reviewed baseline."""
import argparse
import json

from night_worker import sha
import refine_shield_fit as fit
from refine_shield_geometry import make
from refine_shield_pose import solve
from refine_shield_color import bake
from refine_shield_export import build, verify
from refine_shield_quality import measure
from refine_shield_audit import check
from refine_shield_inspect import show, gallery
from refine_shield_movie import movie


def review():
    report=check()
    meta=json.loads((fit.OUT/"videos.json").read_bytes())
    if meta["original"]!=report["source"] or meta["corrected"]!=report["target"]:
        raise ValueError("Video provenance mismatch")
    if len(meta["files"])!=2:
        raise ValueError("Missing video")
    for item in meta["files"]:
        if sha(fit.OUT/item["video"])!=item["sha"]:
            raise ValueError("Video changed")
        if int(item["info"]["nb_read_frames"])!=len(item["chapters"])*60:
            raise ValueError("Incomplete walk")
    if [c["view"] for c in meta["files"][1]["chapters"]]!=list(range(32)):
        raise ValueError("Incomplete orbit")
    print(fit.OUT)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only",action="store_true",help="Recheck the existing GLB, reports and video hashes")
    args=parser.parse_args()
    if not args.check_only:
        fit.observe()
        fit.evidence()
        fit.locate()
        make()
        solve()
        bake()
        build()
        verify(16)
        measure()
        check()
        show()
        gallery()
        movie()
    review()


if __name__=="__main__":
    main()
