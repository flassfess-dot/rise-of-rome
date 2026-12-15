"""Make one local review page for several immutable experiment folders."""
import argparse
from datetime import datetime
import html
import hashlib
import json
import re
from collections import defaultdict

from refine_source import ROOT, ASSETS, discover
from refine_suite import verified
from refine_bind import result as bind_result
from refine_dense import result as dense_result
from night_worker import save,sha
from night_batch import select


def clean_motion(row):
    return not row["peak_pairs"] and not (row.get("dense") or {}).get("peak",0)


def valid_orientation(patch,candidate):
    """Preserve components and bound the separate rest and motion adjustments."""
    orientation=patch["orientation"]
    rest=orientation["rest"]
    track=orientation["translation"]
    return (0<patch["diameter_px"]<=20 and patch["radius"]==13
            and patch["protected"]<=patch["visible"]<=32*patch["footprints"]
            and orientation["components"]==len(candidate["topology"]["component_vertices"])
            and orientation["frozen"] is True and 0<orientation["passed"]<=orientation["tested"]
            and 0<orientation["maximum_px"]<=2.25 and .97<=orientation["area_min"]
            and .985<=orientation["edge_min"]<=orientation["edge_max"]<=1.015
            and 0<rest["contacts"]<=4 and 0<rest["maximum_px"]<=.15 and .43<=rest["area_min"]
            and .70<=rest["edge_min"]<=rest["edge_max"]<=1.3
            and track["joint"]==patch["joint"] and 0<=track["maximum_px"]<=1.
            and 0<=track["acceleration_px"]<=.65)


def valid_fold(patch):
    """Only permit zero pins when a very small shell had no original support."""
    data=patch["fold"]
    a,b=data["before"],data["after"]
    return (0<patch["vertices"]<=8 and 0<patch["diameter_px"]<=4.
            and 0<=patch["protected"]<=5 and patch["background"]>=max(1,8*patch["protected"])
            and patch["protected"]<=patch["visible"]<=patch["footprints"]
            and data["contacts"]>0 and 0<data["affected"]<.075*data["body_vertices"]
            and 0<data["maximum_px"]<=3.5 and 0<=data["acceleration_px"]<=.65
            and 0<data["moved_px"]<=data["maximum_px"]+data["rest_px"]+.0001
            and 0<=data["rest_px"]<=.22 and data["area_min"]>=.43
            and 0<a["compression"]<=b["compression"]<=b["stretch"]<=a["stretch"]
            and 0<=b["strain"]<=a["strain"] and b["reversals"]==0)


def valid_hoof(patch,candidate):
    """Check all measured heights, local coverage, deformation and motion along the loop."""
    data=patch["hoof"]
    a,b=data["before"],data["after"]
    n=data["frames"]
    controls=data["controls"]
    merged=data["merged"]
    if not (n>0 and n*4==candidate["samples"] and data["views"]==32 and data["radius"]==13
            and len(data["reference"])==n and 8<=data["landmarks"]<=data["affected"]
            and len(controls)==len(set(controls)) and 1<len(controls)<=32
            and all(0<j<candidate["bones"] for j in controls)
            and 0<data["weight_count"]<=data["affected"]<=.10*data["body_vertices"]
            and 0<=data["weight_max"]<=.08 and 0<=data["interpolation_px"]<=.001
            and len(merged)>0 and sum(r["vertices"] for r in merged)==patch["vertices"]
            and patch["diameter_px"]==max(r["diameter_px"] for r in merged)<=8.
            and all(0<r["vertices"]<=32 and 0<r["contacts"] and 0<=r["protected"]<=r["background"]
                    and r["joint"] not in controls for r in merged)
            and 0<data["replaced"]<=patch["background"] and 0<=data["retained"]
            and data["replaced"]+data["retained"]==patch["protected"]
            and 0<patch["crossings"]<data["contacts"] and patch["radius"]==6
            and patch["protected"]<=patch["visible"]<=patch["footprints"]):
        return False
    for row in (a,b):
        err=[abs(x-y) for x,y in zip(row["heights"],data["reference"])]
        if (len(row["heights"])!=n or not abs(row["height_max"]-max(err))<.0001
                or not abs(row["height_mae"]-sum(err)/n)<.0001
                or not 0<row["hit"]<=row["union"]<=32*n*27**2
                or row["iou"]!=row["hit"]/row["union"]):return False
    return (0<=b["height_mae"]<=1. and b["height_mae"]<a["height_mae"]
            and 0<=b["height_max"]<=2.5 and b["height_max"]<a["height_max"]
            and 0<a["iou"]<b["iou"]<=1. and 0<a["compression"]<=b["compression"]<=b["stretch"]<=a["stretch"]
            and 0<=b["strain"]<=a["strain"] and b["reversals"]==0 and b["area_ratio"]>.1
            and 0<b["angular_step"]<90. and b["angular_step"]<a["angular_step"]
            and 0<b["peak_speed"]<a["peak_speed"] and 0<b["peak_change"]<a["peak_change"])


def valid_rider(patch,candidate):
    """The recovered contour must survive skinning and stay attached at both ends."""
    data=patch["rider"]
    rest,cleanup=data["rest"],data["cleanup"]
    band,part=data["narrow"],candidate["feature"]
    a,b=band["before"],band["after"]
    ends=part["cap_distances_px"]
    pairs=part["pairs"]
    count=candidate["samples"]
    if not (data["views"]==32 and data["phases"]*4==count and patch["radius"]==6
            and patch["protected"]<=patch["visible"]<=2*patch["footprints"]
            and 0<patch["diameter_px"]<=8 and data["components"]==4
            and data["before_contacts"]>patch["crossings"]>0
            and data["retained"]+data["remainder"]==patch["protected"]
            and 0<data["retained"] and 0<data["remainder"]
            and 0<data["guide_count"]<data["affected"]<=.2*data["body_vertices"]
            and 0<data["detail_count"]<data["body_vertices"]
            and data["area_min"]>0 and data["after"]["reversals"]==0
            and 0<rest["maximum_px"]<=.15 and rest["contacts"]>0 and rest["area_min"]>=.43
            and .70<=rest["edge_min"]<=rest["edge_max"]<=1.30
            and 0<=cleanup["maximum_px"]<=1. and 0<=cleanup["pairs"]<=4
            and .25<data["radius"]==band["radius"]<1.
            and 0<data["length"]<=data["target_length"]<=data["length"]+4.):
        return False
    if not (band==candidate["detail"] and 0<a["pixels"]==b["pixels"]
            and a["hits"]<b["hits"] and b["recall"]>=.9 and a["iou"]<b["iou"]
            and 0<=part["rigid_error_px"]<=.001 and part["max_pairs"]==[0,0,0]
            and len(ends)==len(pairs)==count and all(pair==[0,0,0] for pair in pairs)
            and all(len(dist)==2 and all(0<=v<=1. for v in dist) for dist in ends)
            and part["cap_gap_px"]==max(max(dist) for dist in ends)):
        return False
    # Legacy detail reports store the ratio rather than a separate union counter.
    for row in (a,b):
        hits,total,iou=row["hits"],row["pixels"],row["iou"]
        if not (0<=hits<=total and row["recall"]==hits/total and 0<=iou<=row["recall"]):return False
        if hits:
            if not iou or iou<hits/1.e12:return False
            union=round(hits/iou)
            if row.get("union",union)!=union or union<total or iou!=hits/union:return False
    return True


def valid_surface_patch(candidate):
    """Require the refitted neighbourhood to preserve every supported silhouette pixel."""
    data=candidate.get("corrective") or {}
    if "surface_patch" not in data:return True
    try:
        patch=data["surface_patch"]
        a,b=patch["before"],patch["after"]
        frames=candidate["samples"]*8
        if "rider" in patch:
            if (any(k in patch for k in ("hoof","fold","orientation")) or not valid_rider(patch,candidate)):
                return False
        elif "hoof" in patch:
            if "fold" in patch or "orientation" in patch or not valid_hoof(patch,candidate):return False
        elif "fold" in patch:
            if "orientation" in patch or not valid_fold(patch):return False
        elif "orientation" in patch:
            if not valid_orientation(patch,candidate):return False
        elif not (0<patch["diameter_px"]<=8 and patch["protected"]<=patch["visible"]<=frames):
            return False
        if not (patch["source"]==data["parent"]["hash"] and patch["output"]==candidate["glb"]
                and patch["footprints"]==frames and patch["samples"]==candidate["samples"]*4
                and 0<patch["vertices"]<=64
                and patch["crossings"]>0 and patch["lost"]==[]
                and (0<patch["protected"]<=min(patch["background"],.03*frames) or
                     ("fold" in patch and patch["protected"]==0))
                and 0<a["common"]==b["common"]
                and 0<=b["rgb_mae"]<=a["rgb_mae"]<=255 and 0<=a["iou"]<=b["iou"]<=1):
            return False
        return all(r["common"]<=r["pixels"]<=r["union"] and r["iou"]==r["pixels"]/r["union"]
                   for r in (a,b))
    except (TypeError,KeyError,IndexError,ValueError,ZeroDivisionError):
        return False


def valid_stride(candidate):
    """Check locked ankle, consistent joint lengths and the separated moving patches."""
    data=candidate.get("corrective") or {}
    if "stride" not in data:return True
    try:
        s=data["stride"]
        arm=s["arm"]
        def improves(row):
            a,b=row["before"],row["after"]
            return (0<a["compression"]<=b["compression"]<=b["stretch"]<=a["stretch"]
                    and 0<=b["strain"]<=a["strain"] and b["reversals"]==0)
        return ("surface_patch" not in data and s["source"]==data["parent"]["hash"]
                and s["output"]==candidate["glb"] and s["side"] in ("L","R")
                and len(set(s["leg"]))==3 and s["joint"] not in s["leg"]
                and all(0<j<candidate["bones"] for j in [*s["leg"],s["joint"]])
                and .4<=s["sigma"]<=2. and s["foot_error"]==0 and 0<=s["length_error"]<.0001
                and 0<=s["after_deg"]<90. and 150.<s["before_deg"]<=180.
                and s["hidden"]==4 and 0<s["diameter_px"]<=2. and s["visible"]==s["background"]==0
                and s["views"]==candidate["keys"] and s["samples"]==candidate["samples"]*4
                and 0<s["hidden_contacts"]<s["contacts"] and s["before"]["reversals"]>0
                and improves(s) and 0<s["adjustment"]<=.22 and 0<s["affected"]<=.2*s["body_vertices"]
                and 0<arm["affected"]<.05*s["body_vertices"] and improves(arm)
                and arm["area_min"]>=.43 and 0<=arm["rest_px"]<=.22001
                and 0<=arm["max_weight_change"]<=.16 and len(arm["offset"])==3
                and 0<sum(x*x for x in arm["offset"])<=25.)
    except (TypeError,KeyError,ValueError,IndexError):
        return False


def valid_retention(candidate):
    """Missed pixels cannot be made up by a gain in another projection."""
    data=candidate.get("corrective") or {}
    if "retained" not in data:return True
    try:
        row=data["retained"]
        before,after=row["before"],row["after"]
        return (data["attachment"]["kind"]=="feature"
                and bool(re.fullmatch(r"[a-z0-9_]+",row["solve"]))
                and bool(re.fullmatch(r"[a-f0-9]{64}",row["hash"])) and row["hash"]!=candidate["glb"]
                and 0<row["vertices"]<=candidate["topology"]["vertices_after_weld"]-data["attachment"]["locked"]
                and bool(before["lost"]) and after["lost"]==[]
                and all(0<=p*4<candidate["samples"] and 0<=d<32 and min(x,y)>=0 for p,d,x,y in before["lost"])
                and all(isinstance(s[key],int) and s[key]>=0 for key in ("gained","removed","added")
                        for s in (before,after)))
    except (TypeError,KeyError,ValueError,IndexError):
        return False


def valid_attachment(candidate):
    """Match the locked tracks to the exported component audit."""
    data=candidate.get("corrective") or {}
    if not valid_retention(candidate):return False
    if "attachment" not in data:return True
    try:
        item=data["attachment"]
        count=candidate["samples"]
        kind=item["kind"]
        joint=item["joints"]
        n=item["counts"]
        if not (kind in ("feature","basket","axle")
                and not any(k in data for k in ("stride","surface_patch"))
                and item["output"]==candidate["glb"] and item["source"]==data["parent"]["hash"]
                and item["frames"]*4==count and len(item["errors_px"])==2 and item["maximum_px"]==0.
                and all(0<=err<=.008 for err in item["errors_px"])
                and len(n)==len(joint) and 0<min(n) and sum(n)==item["rigid"]
                and item["rigid"]<=item["locked"]<candidate["topology"]["vertices_after_weld"]):
            return False
        rounding=item.get("serialized")
        if rounding is not None and not (kind=="basket" and rounding["pairs"]>0
                and 0<=rounding["rounding_px"]<=.0001 and rounding["remaining"]==0):
            return False
        section=item.get("section")
        rim=item.get("rim")
        if rim is not None:
            wheels=candidate["wheels"]
            fixed=rim["fixed"]
            coverage=rim["coverage"]
            if not (section is None and kind=="axle" and len(fixed)==len(n)==2
                    and all(0<a<b for a,b in zip(fixed,n))
                    and 0<rim["adjusted"]==item["rigid"]-sum(fixed)
                    and 0<rim["maximum_px"]<=1. and 10<=rim["fade"]<=24
                    and len(rim["shift"])==2 and abs(sum(x*x for x in rim["shift"])-rim["maximum_px"]**2)<1.e-7
                    and .70<=rim["edge_min"]<=rim["edge_max"]<=1.3 and rim["area_min"]>=.43
                    and 0<=rim["body_error_px"]<=.0001
                    and rim["body_vertices"]+item["rigid"]==candidate["topology"]["vertices_after_weld"]
                    and 0<=wheels["profile_mae_after"]==rim["mae"]<rim["prior"]<=1.
                    and wheels["refined"]["coverage"]==coverage and len(coverage)==2
                    and all(abs(x-y)<=.004 for x,y in zip(coverage,wheels["source"]["coverage"],strict=True))):
                return False
        if section is not None:
            wheels=candidate["wheels"]
            target=section["goal"]
            now=section["coverage"]
            old=section["prior_coverage"]
            if not (kind=="axle" and section["spokes"]==wheels["source"]["spokes"]
                    and 0<=section["gain"]<=.30 and 0<=section["depth"]<=.30
                    and 0<section["adjusted"]<item["rigid"] and 0<section["maximum_px"]<=1.
                    and .70<=section["edge_min"]<=section["edge_max"]<=1.30 and section["area_min"]>=.43
                    and 0<=wheels["profile_mae_after"]==section["mae"]<section["prior_mae"]<=1.
                    and target==wheels["source"]["coverage"] and now==wheels["refined"]["coverage"]
                    and len(target)==len(now)==len(old)==2
                    and all(0<=a<=1. and 0<=b<=1. and 0<=c<=1. and abs(b-a)<abs(c-a)
                            for a,b,c in zip(target,now,old))):
                return False
        if kind=="feature":
            f=candidate["feature"]
            dist=f["cap_distances_px"]
            return (joint==["Detail.01"] and n[0] in candidate["topology"]["component_vertices"]
                    and 0<=f["rigid_error_px"]<=.001 and f["max_pairs"]==[0,0,0]
                    and len(dist)==len(f["pairs"])==count and all(x==[0,0,0] for x in f["pairs"])
                    and all(len(row)==2 and all(0<=d<=1. for d in row) for row in dist)
                    and f["cap_gap_px"]==max(max(row) for row in dist) and bool(candidate["detail"]))
        if kind=="basket":
            f=candidate["carried"]
            return (joint==["Basket.Shell"] and n[0] in candidate["topology"]["component_vertices"]
                    and 0<=f["rigid_error_px"]<=.001 and f["max_pairs"]==[0,0,0]
                    and len(f["body_basket_pairs"])==len(f["palm_min_px"])==count
                    and all(x==[0,0,0] for x in f["body_basket_pairs"])
                    and all(0<=v<=1. for v in f["palm_min_px"]) and f["grip_worst_px"]==max(f["palm_min_px"]))
        f=candidate["rolling"]
        wheels=candidate["wheels"]
        return (joint==["Wheel.R","Wheel.L"] and 0<=f["rigid_error_px"]<=.001
                and f["openings"]==[wheels["source"]["spokes"]]*2
                and f["max_pairs"]==[0]*7 and len(f["pairs"])==count and all(x==[0]*7 for x in f["pairs"])
                and f["axis_dot"]>=.99999 and len(f["rotation"])==2
                and all(abs(x["turns"]-1.)<=.0001 and 0<=x["max_step_error_deg"]<=.01 for x in f["rotation"]))
    except (TypeError,KeyError,ValueError,IndexError):
        return False


def valid_interval(candidate):
    """Require clean high-rate scans on the final surface, covering the original contact times."""
    data=candidate.get("corrective") or {}
    if "interval" not in data:return True
    try:
        row=data["interval"]
        times=row["times"]
        n=row["samples"]
        shell=row.get("shell")
        reduction=row.get("contraction")
        region=row.get("fold_region")
        if reduction is not None:
            topology=candidate["topology"]
            movement=reduction["edges"]
            nvert=topology["vertices_after_weld"]
            nf=topology["faces"]
            ends=[edge[k] for edge in movement for k in ("source","target")]
            if (not 1<=len(movement)<=4 or shell or region or row["post_turn"] or
                    "gap" in row or data.get("attachment") or not .9<=reduction["normal_min"]<=1.00001
                    or any(not 0<edge["length"]<=2. for edge in movement)
                    or reduction["vertices_after"]!=nvert or reduction["vertices_before"]!=nvert+len(movement)
                    or reduction["faces_after"]!=nf or reduction["faces_before"]!=nf+2*len(movement)
                    or reduction["components"]!=len(topology["component_vertices"])
                    or 2*reduction["euler"]!=2*nvert-nf or len(ends)!=len(set(ends))
                    or not 0<=min(ends)<=max(ends)<reduction["vertices_before"]):return False
        if region is not None:
            if (shell or not row["turns"] or row["post_turn"] or "gap" in row or data.get("attachment")
                    or region["source"]!=row["hash"] or region["output"]!=candidate["glb"]
                    or data["parent"]!=dict(hash=row["hash"],version=row["solve"])
                    or region["footprints"]!=candidate["samples"]*8 or region["lost"]!=[]
                    or not 0<=region["protected"]<=5 or not region["before"]["iou"]<=region["after"]["iou"]<=1.
                    or not 0<region["vertices"]<=8 or region["radius"]!=6):return False
        if ("gap" in row or "radius" in row) and (shell or not 1.e-5<=row["gap"]<=.02
                or not isinstance(row["radius"],int) or not 1<=row["radius"]<=192):return False
        if shell is not None:
            ids=shell["vertices"]
            if not (4<=len(set(ids))==len(ids)<=8 and min(ids)>=0
                    and max(ids)<candidate["topology"]["vertices_after_weld"]+len(ids)
                    and 0<shell["diameter_px"]<=2. and 0<=shell["visible"]<=12
                    and shell["supported"]==shell["background"]==0 and not row["turns"]
                    and shell["identical_masks"]==candidate["samples"]*8
                    and not row["post_turn"]):
                return False
        if not (row["steps"]==128 and row["local_steps"]==1024 and n==candidate["samples"]*32
                and row["output"]==candidate["glb"] and bool(re.fullmatch(r"[a-z0-9_]+",row["solve"]))
                and bool(re.fullmatch(r"[a-f0-9]{64}",row["hash"])) and row["hash"]!=candidate["glb"]
                and 0<=row["post_turn"]<=row["before"] and 0<len(times)<=row["before"]
                and times==sorted(set(times)) and 0<=times[0]<=times[-1]<n
                and row["after"]==row["local_after"]==0 and 0<=row["maximum_px"]<=.5
                and 0<=row["vertices"]<candidate["topology"]["vertices_after_weld"]
                and (row["vertices"]>0)==(row["maximum_px"]>0.) and (row["vertices"] or row["turns"] or shell or reduction)
                and bool(row["turns"] or shell or reduction)==(row["post_turn"]<row["before"])):
            return False
        rigid=row.get("rigid_check")
        if rigid is not None:
            checked=rigid["check"]
            observed=rigid["source"]
            if ((data.get("attachment") or {}).get("kind")!="basket" or
                    not row["turns"] or "gap" in row or shell or row["post_turn"] or
                    not set(times)<=set(observed) or observed!=sorted(set(observed)) or
                    checked!=sorted(set(checked)) or not {t*8 for t in observed}<=set(checked) or
                    not all(isinstance(t,int) and 0<=t<8*n for t in checked) or
                    rigid["blender"]!=[[t,0] for t in checked]):return False
        elif data.get("attachment"):return False
        targets={(t*8+i)%(8*n) for t in times for i in range(-108,109)}
        if not len(targets)<=row["local_samples"]<=8*n:return False
        for before,after in row["turns"]:
            if (len(before)!=2 or len(after)!=2 or any(len(set(f))!=3 for f in before+after)
                    or set(sum(before,[]))!=set(sum(after,[])) or len(set(sum(after,[])))!=4
                    or set(before[0])&set(before[1])==set(after[0])&set(after[1])):
                return False
        return True
    except (TypeError,KeyError,ValueError,IndexError):
        return False


def valid_coverage(candidate):
    """Local tuning must be tied to the input spline, the export and the phase count."""
    data=candidate.get("corrective") or {}
    if "coverage" not in data:return True
    try:
        fit=data["coverage"]
        n=candidate["samples"]//4
        contact=fit["times"]
        times={(t*8+i)%(1024*n) for t in contact for i in range(-108,109)}
        if "recovery" in fit:
            row=fit["recovery"]
            keys=row["decline"]
            log=row["steps"]
            if ("attachment" in data or not keys or not log
                    or not re.fullmatch(r"[a-z0-9_]+",row["version"])
                    or not re.fullmatch(r"[a-f0-9]{64}",row["glb"])
                    or row["glb"] in (fit["source"],fit["output"])
                    or any(not 0<=d<32 or not 0<=p<n for d,p in keys)
                    or any(not step["controls"]>0 or not step["keys"] for step in log)
                    or not set(map(tuple,keys))<=set(map(tuple,log[0]["keys"]))):return False
        if "attachment" in data:
            item=data["attachment"]
            if not (fit["fixed"]==item["locked"] and valid_attachment(candidate)):return False
            if item["kind"]=="basket":
                proof=fit["rigid_check"]
                checked=proof["check"]
                if (checked!=sorted(set(checked)) or proof["source"]!=contact or
                        not {t*8 for t in contact}<=set(checked) or
                        not all(isinstance(t,int) and 0<=t<1024*n for t in checked) or
                        proof["blender"]!=[[t,0] for t in checked]):return False
            elif "rigid_check" in fit:return False
            if item["kind"]=="feature":
                change=fit["line"]
                if change["lost"]!=[] or not all(isinstance(change[k],int) and change[k]>=0
                        for k in ("added","removed","gained")):return False
            elif "line" in fit:return False
        elif any(k in fit for k in ("fixed","rigid_check","line")):return False
        return (fit["source"]==data["parent"]["hash"] and fit["output"]==candidate["glb"]
                and fit["source"]!=fit["output"] and fit["steps"]>0
                and 0.<fit["cap"]<=.4 and 0.<fit["maximum_px"]<=.5
                and fit["views"]==32 and fit["period"]==n and fit["samples"]==128*n
                and fit["local"]==len(times) and contact==sorted(set(contact))
                and all(0<=t<128*n for t in contact)
                and not any(k in data for k in ("interval","surface_patch","stride","retained")))
    except (TypeError,KeyError,ValueError,ZeroDivisionError):
        return False


def valid_openings(candidate):
    """Match the carved regions to the original faces, attachment tracks and exported UV atlas."""
    data=candidate.get("corrective") or {}
    if "openings" not in data:return True
    try:
        row=data["openings"]
        n=row["period"]
        fixed=data["attachment"]
        top=candidate["topology"]
        tile=row["tile"]
        areas=row["regions"]
        bearings=set()
        if (row["source"]!=data["parent"]["hash"] or row["output"]!=candidate["glb"]
                or row["source"]==row["output"] or fixed["kind"]!="axle" or fixed["locked"]!=row["fixed"]
                or fixed["source"]!=row["source"] or fixed["output"]!=row["output"]
                or not re.fullmatch(r"[a-f0-9]{64}",row["remap"])
                or any(k in data for k in ("interval","surface_patch","coverage","stride","retained"))
                or row["views"]!=32 or n*4!=candidate["samples"] or n*128!=row["samples"]
                or row["contacts"]!=0 or not 0<=row["maximum_px"]<=.18001
                or not n/2<row["threshold"]<=n or not 0<row["area_min"]
                or not 0<tile["rays"]<=data["texture"]["rays"] or not 0<tile["observed"]<=tile["side"]**2
                or not 0<row["preserved"]<row["faces"] or not areas
                or row["components"]!=len(top["component_vertices"]) or row["vertices"]!=top["vertices_after_weld"]
                or row["faces"]!=top["faces"] or 2*row["euler"]!=2*row["vertices"]-row["faces"]
                or not 0<row["new_vertices"]<row["vertices"]):return False
        for area in areas:
            anchors=area["anchors"]
            if (not anchors or area["removed_volume"]<=0 or area["new_faces"]<=0
                    or area["removed_faces"]<=0 or area["new_vertices"]<=0 or
                    [[a["view"],a["x"],a["y"]] for a in anchors]!=area["settings"]["seeds"]):return False
            for key in anchors:
                pixels=key["pixels"]
                if not (0<=key["view"]<32 and min(key["x"],key["y"])>=0 and 8<=pixels<=400 and
                        row["threshold"]*pixels<=key["samples"]<=n*pixels):return False
                bearings.add(key["view"])
        return (len(bearings)>=2 and sum(a["new_vertices"] for a in areas)==row["new_vertices"]
                and row["preserved"]+sum(a["new_faces"] for a in areas)==row["faces"]
                and row["preserved"]+sum(a["removed_faces"] for a in areas)==row["original_faces"])
    except (TypeError,KeyError,ValueError,IndexError):
        return False


def valid_standing(candidate):
    """A standing driver must survive as a distinct, closed part on the same wheel tracks."""
    meta=candidate.get("corrective") or {}
    if "standing" not in meta:return True
    try:
        row=meta["standing"]
        top=candidate["topology"]
        fixed=meta["attachment"]
        name=candidate["name"]
        if "roles" in row:
            parts=row["roles"]
            required={"Driver","Body","Deck","Frame","Wheel.R","Wheel.L"}
            if name=="scythed_chariot":required.update(["Horse.R","Horse.L","Drawbar"])
            else:required.add("Horse")
            if name=="chariot_archer":required.update(["Rail","Upright","Trim"])
            fixed_parts=sum(parts.get(key,0) for key in ("Deck","Frame","Rail","Body","Upright","Trim"))
            if (not required<=set(parts) or min(parts.values())<=0 or sum(parts.values())!=row["vertices"]
                    or row["driver"]!=parts["Driver"] or row["floor"]>parts["Deck"]
                    or row["rigid_structure"]!=fixed_parts or row["sole"]!=40
                    or parts["Wheel.R"]+parts["Wheel.L"]!=fixed["rigid"]):return False
        elif name!="chariot_archer":return False
        return (name in ("chariot_archer","chariot","scythed_chariot") and row["period"]==45 and row["views"]==32
                and row["samples"]==45*128 and row["contacts"]==0 and candidate["samples"]==45*4
                and row["source"]==meta["parent"]["hash"]==fixed["source"]
                and row["output"]==candidate["glb"]==fixed["output"] and row["source"]!=row["output"]
                and fixed["locked"]==row["fixed"] and fixed["kind"]=="axle"
                and bool(re.fullmatch(r"[a-f0-9]{64}",row["remap"]))
                and row["components"]==len(top["component_vertices"]) and row["driver"] in top["component_vertices"]
                and row["vertices"]==top["vertices_after_weld"] and row["faces"]==top["faces"]
                and 0<row["driver_faces"]<row["faces"] and 0<row["preserved"]<row["original_faces"]
                and 0.<row["gap_px"]<.3 and 0<row["sole"]<row["driver"] and 0<row["floor"]<row["vertices"]
                and 0<=row["station"]<candidate["bones"]
                and not any(k in meta for k in ("openings","interval","coverage","surface_patch","stride","retained")))
    except (TypeError,KeyError,ValueError,IndexError):
        return False


def valid_correction(candidate):
    """Both replays must independently reproduce the same bounded cyclic controls."""
    data=candidate.get("corrective") or {}
    dense=candidate.get("dense") or {}
    count=candidate["samples"]
    if not valid_standing(candidate):return False
    if not valid_interval(candidate) or not valid_coverage(candidate) or not valid_openings(candidate):return False
    if not valid_surface_patch(candidate) or not valid_stride(candidate) or not valid_attachment(candidate):return False
    try:
        last=data["guard"][-1]
        k=data["knots"]
        split=data.get("split")
        if split is not None and (split["samples"]!=count*4 or split["inserted"]<=0 or
                not 0<=split["maximum_px"]<=split["tolerance"]<=.10):return False
        if (not 4<=k<=min(count//4,24) or k!=data["options"]["knots"] or
                data["samples"]!=count*4 or dense["substeps"]!=16 or dense["samples"]!=count*4 or
                dense["peak"] or candidate["peak_pairs"] or candidate["topology"].get("rest_crossing_pairs",1)
                or last["contacts"] or last["unsafe"] or not last["area_min"]>=.43 or
                not .70<=last["edge_min"]<=last["edge_max"]<=1.30 or
                not 0<=last["acceleration_px"]<=.65 or not 0<=last["support_px"]<=.30 or
                not 0<=last["maximum_px"]<=data["options"]["maximum"]+.0001<=1.0001 or
                not 0<=data["replay_px"]<=.008):
            return False
        for row,n in [(candidate["replay"],count),(dense["corrective"],count*4)]:
            if (row["frames"]!=n+1 or row["targets"]!=k or
                    not 0<=row["position_error_px"]<=.008 or not 0<=row["weight_error"]<=.0002):
                return False
    except (TypeError,KeyError,IndexError):
        return False
    return True


def valid_binding(candidate):
    """The local patch cannot lose a supporting pixel or reintroduce a contact."""
    data=candidate.get("binding")
    try:
        audit=candidate["dense"]
        a,b=data["before"],data["after"]
        return (audit["substeps"]==16 and audit["samples"]==data["samples"]==candidate["samples"]*4
                and clean_motion(candidate) and candidate["topology"]["rest_crossing_pairs"]==0
                and 0<data["maximum_px"]<=1.5 and 0<=data["acceleration_px"]<=.65
                and 0<len(data["times"])<=data["prior_contacts"]
                and len(data["local_delta"])*16==data["samples"]
                and 0<len(data["vertices"])==a["vertices"]==b["vertices"]<=64
                and data["lost_pixels"]==0 and b["supported"]>=a["supported"]
                and b["background"]<=a["background"])
    except (TypeError,KeyError,IndexError):
        return False


def valid_drums(accepted,candidate):
    """Both the face pattern in renders and each physical shell must turn once."""
    try:
        data=candidate["drums"]
        local=candidate["disc_match"]
        dense=candidate["dense"]
        audit=dense["drums"]
        old,new=local["before"],local["after"]
        return (local["source"]==data["source"] and local["source"]["turns"]==[1.]*4
                and old["glb"]==accepted["glb"] and new["glb"]==dense["glb"]==candidate["glb"]
                and new["speed"]==local["source"]["speed"] and len(new["mae"])==len(old["mae"])==4
                and all(0<=a<b for a,b in zip(new["mae"],old["mae"]))
                and dense["substeps"]==16 and audit["frames"]==candidate["samples"]*4+1
                and len(audit["rotation"])==4 and audit["openings"]==[0]*4
                and 0<=audit["rigid_error_px"]<=.001 and candidate["topology"]["rest_crossing_pairs"]==0
                and clean_motion(candidate) and all(abs(x["turns"]-1.)<.0001 and x["axis"][0]>.9999
                and 0<=x["max_step_error_deg"]<.01 for x in audit["rotation"]))
    except (TypeError,KeyError,IndexError):
        return False


def regressions(accepted,candidate):
    """Compare measured results only when the reference and the checks coincide."""
    if accepted["reference"]!=candidate["reference"] or accepted["samples"]!=candidate["samples"]:
        return ["разные исходные данные"]
    a,b=accepted["after"],candidate["after"]
    flags=[label for k,label in [("mean","среднее"),("worst","минимум"),("bottom","низ")]
           if b[k]<a[k]]
    if b["rgb_mae"]>a["rgb_mae"]:flags.append("цвет")
    if any(candidate[k]>accepted[k] for k in ["peak_pairs","hits","total_pairs"]):
        flags.append("пересечения")
    if candidate.get("dense") and candidate["dense"]["peak"] and not candidate["peak_pairs"]:
        flags.append("пересечения между стандартными отсчётами")
    if accepted.get("dense") and candidate.get("dense") and accepted["dense"]["substeps"]==candidate["dense"]["substeps"]:
        if any(candidate["dense"].get(k,0)>accepted["dense"].get(k,0) for k in ("peak","total","hits")):
            flags.append("больше пересечений при частой проверке")
    if accepted.get("dense") and (
            not candidate.get("dense") or candidate["dense"]["substeps"]<accepted["dense"]["substeps"]):
        flags.append("не хватает промежуточных проверок")
    if candidate.get("binding") is not None and not valid_binding(candidate):
        flags.append("смещение фрагмента")
    if candidate.get("isolated") and (not clean_motion(candidate) or
            candidate["topology"].get("rest_crossing_pairs",1)!=0):
        flags.append("остаточный контакт")
    if candidate.get("corrective") is not None and not valid_correction(candidate):
        flags.append("контроль формы шага")
    interval=(candidate.get("corrective") or {}).get("interval") or {}
    if isinstance(interval,dict) and interval.get("fold_region") and interval.get("hash")!=accepted.get("glb"):
        flags.append("другая исходная складка")
    patch=(candidate.get("corrective") or {}).get("surface_patch")
    if patch and (not isinstance(patch,dict) or patch.get("source")!=accepted.get("glb")):
        flags.append("другая исходная поверхность")
    item=(candidate.get("corrective") or {}).get("attachment")
    occupant=(candidate.get("corrective") or {}).get("standing")
    if (accepted.get("corrective") or {}).get("standing") and not occupant:
        flags.append("пропало подтверждение раздельного возницы")
    if occupant and (not isinstance(occupant,dict) or occupant.get("original_faces")!=accepted["topology"].get("faces")
            or occupant.get("original_vertices")!=accepted["topology"].get("vertices_after_weld")):
        flags.append("другая исходная сетка кузова")
    gap=(candidate.get("corrective") or {}).get("openings")
    if gap and (not isinstance(gap,dict) or gap.get("original_faces")!=accepted["topology"].get("faces")
                or gap.get("original_vertices")!=accepted["topology"].get("vertices_after_weld")
                or gap.get("components")!=len(accepted["topology"].get("component_vertices",[]))):
        flags.append("другая исходная сетка проёмов")
    if item and (not isinstance(item,dict) or item.get("source")!=accepted.get("glb")):
        flags.append("другое основание для проверки предмета")
    stride=(candidate.get("corrective") or {}).get("stride")
    if stride and (not isinstance(stride,dict) or stride.get("source")!=accepted.get("glb")):
        flags.append("другая исходная походка")
    if accepted.get("oars") or candidate.get("oars"):
        audit=candidate.get("dense") or {}
        row=audit.get("rowing")
        if (not candidate.get("oars") or not row or audit["substeps"]!=16 or
            row["samples"]!=candidate["samples"]*4 or row["oars"]!=30 or
            row["measurements"]!=row["samples"]*30 or
            not 0<=row["line_error_px"]<=.001 or not 0<=row["plane_error_px"]<=.001 or
            not row["step_min_px"]>0. or not 0<=row["gap_max_px"]<=1. or
            audit["peak"] or candidate["topology"].get("rest_crossing_pairs",1)):
            flags.append("вёсла")
    if (candidate.get("drums") is not None or accepted.get("drums") is not None) and not valid_drums(accepted,candidate):
        flags.append("рисунок и вращение четырёх колёс")
    if accepted.get("wheels"):
        prior=accepted["wheels"]
        rim=item.get("rim") if isinstance(item,dict) else None
        if rim is not None and (not isinstance(rim,dict) or
                rim.get("prior_coverage")!=prior["refined"].get("coverage")
                or rim.get("prior")!=prior["profile_mae_after"]):
            flags.append("другой исходный профиль обода")
        section=item.get("section") if isinstance(item,dict) else None
        if section is not None and (not isinstance(section,dict)
                or section.get("prior_coverage")!=prior["refined"].get("coverage")
                or section.get("prior_mae")!=prior["profile_mae_after"]):
            flags.append("другой исходный профиль спиц")
        new=candidate.get("wheels")
        check=candidate.get("rolling")
        if (not new or new["source"]!=prior["source"] or
            new["profile_mae_after"]>prior["profile_mae_after"] or
            new["refined"]["spokes"]!=prior["source"]["spokes"] or
            abs(new["refined"]["turns"]-1)>.05):flags.append("профиль колёс")
        if (not check or check["openings"]!=[prior["source"]["spokes"]]*2 or
            any(check["max_pairs"][1:4]) or check["axis_dot"]<.99999 or
            check["rigid_error_px"]>.001 or len(check["rotation"])!=2 or
            any(abs(r["turns"]-1.)>.0001 or r["max_step_error_deg"]>.01 for r in check["rotation"])):
            flags.append("вращение")
        if (accepted.get("separation") and (not candidate.get("separation") or not check or
            (check["min_gap_px"] or 0.)<=0 or check["max_pairs"][4])):
            flags.append("разделение упряжки")
    if accepted.get("detail"):
        prior=accepted["detail"]
        item=candidate.get("detail")
        if (not item or item["before"]!=prior["before"] or
            any(item["after"][k]<prior["after"][k] for k in ("recall","iou"))):
            flags.append("тонкая деталь")
        check=candidate.get("feature")
        if not check or check["max_pairs"][2] or check["rigid_error_px"]>.001:
            flags.append("жёсткость линии")
        if (candidate.get("guided") or "cap_gap_px" in (check or {}) or
                "cap_gap_px" in (accepted.get("feature") or {})):
            ends=(check or {}).get("cap_distances_px",[])
            if (not check or check["max_pairs"][1] or len(ends)!=candidate["samples"] or
                not ends or any(len(pair)!=2 or not all(0<=d<=1. for d in pair) for pair in ends) or
                check.get("cap_gap_px")!=max(max(pair) for pair in ends)):
                flags.append("крепление линии")
    if accepted.get("carried"):
        prior=accepted["carried"]
        item=candidate.get("carried")
        if (not item or item["max_pairs"][1]>prior["max_pairs"][1] or
            item["max_pairs"][2]>prior["max_pairs"][2] or item["rigid_error_px"]>.001 or
            item["grip_worst_px"] is None or item["grip_worst_px"]>1.0):
            flags.append("корзина")
    # Retain the lighter rig when only sub-pixel rounding changed after a patch split.
    if (candidate.get("controls") and candidate.get("bones",0)>accepted.get("bones",0) and
        max(b[k]-a[k] for k in ("mean","worst","bottom"))<.00001 and a["rgb_mae"]-b["rgb_mae"]<.01 and
        candidate["total_pairs"]>=accepted["total_pairs"] and
        candidate["topology"].get("rest_crossing_pairs",0)>=accepted["topology"].get("rest_crossing_pairs",0)):
        flags.append("добавлены кости без заметного выигрыша")
    if candidate["loop"]>1.e-5:flags.append("стык цикла")
    topo=candidate["topology"]
    if "rest_crossing_pairs" in accepted.get("topology",{}) or "rest_crossing_pairs" in topo:
        if topo.get("rest_crossing_pairs",float("inf"))>accepted.get("topology",{}).get("rest_crossing_pairs",0):
            flags.append("пересечения в исходной позе")
    if any(topo.get(k,1) for k in ("boundary_edges","edges_over_two_faces","rest_area_under_1e-12_m2")):
        flags.append("топология")
    return flags


def restore_selection(models,prior):
    """Refresh audits on an archived selection before judging any new candidate."""
    if prior.get("pending") or not prior.get("variants") or set(models)!=set(prior["variants"]):
        raise ValueError("Incomplete prior roster")
    for name,old in prior["variants"].items():
        by_version={r["version"]:r for r in models[name]}
        if not old or old[-1].get("regressions") or len(by_version)!=len(models[name]):
            raise ValueError(f"Bad prior selection for {name}")
        ordered=[]
        for item in old:
            row=by_version.pop(item["version"],None)
            if (not row or row["name"]!=name or any(
                    item[k]!=row[k] for k in ("name","reference","after","samples","total_pairs","peak_pairs","topology"))
                    or ("glb" in item and item["glb"]!=row["glb"])):
                raise ValueError(f"Different or missing prior model for {name}")
            row["regressions"]=item["regressions"]
            ordered.append(row)
        if by_version:raise ValueError(f"New files inside the archived batch for {name}")
        models[name]=ordered


def motion_status(row):
    scan=row.get("motion")
    if not scan:return "нет проверки с 128 отсчётами"
    if scan["hits"]:return "контакт между отсчётами в Blender"
    if scan["partial"]:return "проверена часть сигналов видеокарты"
    return ""


def wheel_probes(root):
    """Separate silhouette diagnostics from material experiments on a named earlier model."""
    name="chariot_archer"
    source=root/"rim_v403"/name/"walk.glb"
    report=root/"gap_v500"/name
    material=root/"metal_v464"/name
    light=root/"glint_v428"/name
    if not source.is_file() or not (report/"breakdown.json").is_file():return ""
    digest=sha(source)
    result=json.loads((report/"breakdown.json").read_bytes())
    pic=report/"breakdown.png"
    if (digest!=result["glb"] or not pic.is_file() or sha(pic)!=result["preview"]
            or result["frames"]!=1440 or result["margin_px"]!=3):return ""
    fixed=result["fraction"]["body"]+result["fraction"]["far"]
    links=[f'<a href="gap_v500/{name}/breakdown.png">Карта расхождений</a>',
           f'<a href="gap_v500/{name}/breakdown.json">Все 1 440 измерений</a>']
    if (light/"stats.json").is_file() and (light/"experiment.mp4").is_file():
        row=json.loads((light/"stats.json").read_bytes())
        if row["glb"]==digest and row["sha256"]==sha(light/"experiment.mp4"):
            links.append(f'<a href="glint_v428/{name}/experiment.mp4">Свет на спицах · видео</a>')
    if all((material/k).is_file() for k in ("material.json","control.json","views.html","walk.glb")):
        row=json.loads((material/"material.json").read_bytes())
        test=json.loads((material/"control.json").read_bytes())
        if row["original"]==digest and row["glb"]==test["glb"]==sha(material/"walk.glb") and len(test["views"])==26:
            links.append(f'<a href="metal_v464/{name}/views.html">Металлический материал · 26 ракурсов</a>')
    return ('<details><summary>Колесница с лучником · отдельные эксперименты с версией rim_v403</summary>'
            f'<p>Правка одних колёс внутри их выпуклых оболочек с запасом в три пикселя оставляет как минимум {fixed:.1%} '
            f'расхождений силуэта. Верхняя граница среднего IoU при этом условии — {result["bound"]:.2%}. '
            'Опыты с освещением и материалом показаны отдельно от основной сборки.</p>'
            '<p>'+" · ".join(links)+'</p></details>')


def build(versions,candidates=(),batch=None,snapshot=None,baseline=None,motion=False):
    if snapshot is not None and not re.fullmatch(r"[a-z][a-z0-9_]{0,40}",snapshot):
        raise ValueError("Invalid snapshot name")
    label="review" if snapshot is None else "review_"+snapshot
    root=ROOT/"experiments"
    units=select(discover(ASSETS),None,None,None)
    wanted={x.name for x in units}
    models=defaultdict(list)
    archive=None
    if baseline is not None:
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,40}",baseline) or baseline==snapshot:
            raise ValueError("Invalid or overwritten baseline")
        archive=json.loads((root/f"review_{baseline}.json").read_bytes())
        if list(versions)!=archive["versions"] or list(candidates[:len(archive["candidates"])])!=archive["candidates"]:
            raise ValueError("The original review must be a prefix of this plan")
        cutoff=len(versions)+len(archive["candidates"])
    if len(set(versions)|set(candidates))!=len(versions)+len(candidates):raise ValueError('Specify each version only once')
    for index,version in enumerate([*versions,*candidates]):
        if archive and index==cutoff:restore_selection(models,archive)
        if not re.fullmatch(r"[a-z0-9_]+",version):
            raise ValueError(version)
        plan=root/version/"continue.json"
        dense_queue=plan.is_file() and json.loads(plan.read_bytes()).get("dense",False)
        for file in sorted((root/version).glob("*/report.json")):
            folder=file.parent
            if not verified(folder):
                print("Skipping incomplete folder",folder,flush=True)
                continue
            r=json.loads(file.read_bytes())
            key=r["name"]
            if key not in wanted or folder.name!=key:
                continue
            def load(path):
                return json.loads((folder/path).read_bytes()) if (folder/path).is_file() else None
            data=dict(name=key,version=version,glb=r["hashes"]["walk.glb"],before=r["before"],after=r["after"],
                      samples=r["samples"],peak_pairs=r["max_pairs"],phase=r["peak"],
                      hits=r["hit_samples"],loop=r["loop_error"],topology=r["topology"],
                      keys=r["registration"]["period"]*32,checks=r["checks"],
                      wheels=load("wheels.json"),detail=load("detail.json"),narrow=load("thin-region.json"),
                      separation=load("separation.json"),contacts=load("contacts.json"),islands=load("islands.json"))
            data["oars"]=(folder/"oars.json").is_file()
            thin=load("thin-previous.json")
            if thin:
                from refine_detail import reference
                metric=thin["summary"]
                prior,digest=reference(r,metric["reference"])
                if (metric["hashes"]!=[digest,r["hashes"]["walk.glb"]] or sha(prior)!=digest
                        or metric["frames"]!=data["keys"] or metric["unit"]!=key or metric["version"]!=version):
                    raise ValueError(f"Different models for thin detail audit {folder}")
                data["thin_previous"]=metric
            data["guided"]=any((folder/k).is_file() for k in ("guide.json","profile.json"))
            if (folder/"repair.json").is_file():data["repair"]=load("repair.json")["visibility"]["counts"]
            if "rest_crossing_pairs" not in data["topology"]:
                record=bind_result(root,r["hashes"]["walk.glb"])
                if record and record["topology"]==r["topology"]:
                    data["topology"]["rest_crossing_pairs"]=record["rest_crossing_pairs"]
                    data["bind_report"]="bind_checks/"+record["glb"]+".json"
            audit=ROOT/"consistency"/(key+".json")
            data["conflict"]=None
            if audit.is_file():
                report=json.loads(audit.read_bytes())
                if report["registration"]==r["registration"]:
                    data["conflict"]=report["worst"]
            geometry=load("geometry.json")
            data["dense"]=dense_result(root,r["hashes"]["walk.glb"],geometry["crossing_pairs"],
                                       data["topology"].get("rest_crossing_pairs"))
            data["corrective"]=load("corrective.json")
            data["drums"]=load("drums.json")
            data["disc_match"]=load("disc_match.json")
            data["binding"]=load("binding.json")
            data["isolated"]=load("isolated.json")
            data["replay"]=geometry.get("corrective")
            has_shells=any(x.get("substeps")==16 for x in data.get("islands") or [])
            if (dense_queue or has_shells or data["oars"] or data["isolated"] or data["binding"] or data["drums"] or data["corrective"] is not None) and (not data["dense"] or data["dense"]["substeps"]!=16):
                print("Awaiting 16-way audit",folder,flush=True)
                continue
            data.update(bones=geometry["bones"],controls=(folder/"controls.json").is_file())
            data.update(reference=hashlib.sha256(json.dumps([r["registration"],r["angle"],r["previous_hash"]],
                                    sort_keys=True).encode()).hexdigest(),
                        total_pairs=sum(geometry["crossing_pairs"]),carried=geometry.get("carried"),feature=geometry.get("feature"),rolling=geometry.get("rolling"),regressions=[])
            if data["corrective"] is not None and not valid_correction(data) and not (version in candidates and models[key]):
                print("Skipping unchecked corrective surface",folder,flush=True)
                continue
            if motion:
                from refine_motion import result as motion_result
                data["motion"]=motion_result(root,data["glb"],data["samples"]//4)
            if version in candidates and models[key]:
                data["regressions"]=regressions(models[key][-1],data)
                if motion and (not archive or index>=cutoff) and motion_status(data):
                    data["regressions"].append(motion_status(data))
                if data["regressions"]:
                    models[key].insert(len(models[key])-1,data)
                    continue
            models[key].append(data)

    if archive and cutoff==len(versions)+len(candidates):restore_selection(models,archive)

    def issue_score(x):
        return x["after"]["worst"]

    # Version order is explicit so a new experiment cannot silently replace a
    # comparison just because it scored higher on one of the metrics.
    order=sorted(models,key=lambda k:issue_score(models[k][-1]))
    rows=[]
    def row(x,alternate=False):
        a,b=x["before"],x["after"]
        name=x["name"]
        base=x["version"]+"/"+name+"/"
        tag=x["version"]
        links=" ".join(f'<a href="{base}{file}">{text}</a>' for file,text in [
            ("compare.mp4","Видео"),("old-worst.png","До"),("worst.png","После"),("peak-nearest.png","Контакт"),
            ("walk.glb","GLB"),("report.json","JSON")] if (root/base/file).is_file() and (file!="peak-nearest.png" or x["peak_pairs"]))
        note=""
        if x["narrow"] and x["narrow"]["summary"]["pixels"]:
            z=x["narrow"]["summary"]
            note=f'Тонкие области · полнота {z["before"]:.1%} → {z["after"]:.1%}'
        if x.get("thin_previous") and x["thin_previous"]["pixels"]:
            z=x["thin_previous"]
            note+=f' <a href="{base}thin-previous.json">Тонкие области от {html.escape(z["reference"])} · полнота {z["before"]:.1%} → {z["after"]:.1%}</a>'
        if x["detail"]:
            z=x["detail"]
            note=f'Тонкая линия · доля восстановленных пикселей {z["before"]["recall"]:.1%} → {z["after"]["recall"]:.1%}, IoU {z["after"]["iou"]:.1%}'
        if x["feature"]:
            z=x["feature"]
            note+=f' · макс. пар на теле {z["max_pairs"][0]}, с линией {z["max_pairs"][1]}, внутри линии {z["max_pairs"][2]}'
            if "cap_gap_px" in z:
                note+=f' · <a href="{base}geometry.json">Макс. зазор у концов {z["cap_gap_px"]:.2f} пикс.</a>'
        if x["wheels"]:
            z=x["wheels"]
            note=f'Спиц {z["source"]["spokes"]} · оборотов {z["refined"]["turns"]:.3f} · ошибка профиля {z["profile_mae_before"]:.1%} → {z["profile_mae_after"]:.1%}'
        if x["rolling"]:
            z=x["rolling"]
            note+=f' · <a href="{base}geometry.json">Окна между спицами {z["openings"][0]} / {z["openings"][1]}</a>'
            note+=f' · пик контактов колёс с другими частями {max(a[2]+a[3] for a in z["pairs"])}'
            if z["min_gap_px"] is not None:
                note+=f' · мин. зазор на четвертях фазы {z["min_gap_px"]:.2f} пикс.'
        if x["separation"]:
            note+=f' · мин. зазор между лошадьми {x["separation"]["min_gap_px"]:.2f} пикс.'
        if x["contacts"]:
            note+=f' Замер до правки сетки · максимум {x["contacts"][0][1]} пар на GPU'
        if x["conflict"] and x["conflict"]["conflict_3"]:
            z=x["conflict"]
            note+=f' <a href="../consistency/{name}.json">Исходник D{z["direction"]:02} · фаза {1+z["phase"]} · расхождение {z["conflict_3"]} / {z["pixels"]} пикс.</a>'
        bind_count=x["topology"].get("rest_crossing_pairs")
        if bind_count is not None:
            url=x.get("bind_report",base+"geometry.json")
            note+=f' · <a href="{url}">В исходной позе пересечений {bind_count}</a>'
        if x["dense"]:
            z=x["dense"]
            note+=f' · <a href="{z["path"]}">Проверка между кадрами · {z["hits"]} из {z["samples"]} с пересечениями</a>'
        if x.get("disc_match"):
            z=x["disc_match"]
            note+=f' · <a href="{base}disc_match.json">4 колеса · ошибка яркости {sum(z["before"]["mae"])/4:.2f} → {sum(z["after"]["mae"])/4:.2f}</a>'
        if x.get("binding"):
            z=x["binding"]
            note+=f' · <a href="{base}binding.json">Кость {z["joint"]} · сдвиг до {z["maximum_px"]:.3f} пикс. · сохранено {z["before"]["supported"]} пикс.</a>'
        if x.get("isolated"):
            z=x["isolated"]
            note+=f' · <a href="{base}isolated.json">Контакт на отсчёте {1+z["substep"]} · сдвиг до {z["maximum_px"]:.3f} пикс.</a>'
        if x.get("corrective") and x["corrective"].get("guard"):
            z=x["corrective"]
            last=z["guard"][-1]
            if isinstance(z.get("attachment"),dict) and valid_attachment(x):
                item=z["attachment"]
                note+=f' · защищено {item["locked"]} вершин, из них {item["rigid"]} на жёстких деталях'
                if item.get("rim"):
                    s=item["rim"]
                    note+=f' · ошибка профиля спиц {s["prior"]:.4f} → {s["mae"]:.4f}, обе ступицы закреплены'
                    record=root/"delta_v411"/name/"compare.json"
                    if record.is_file() and record.with_suffix(".png").is_file():
                        comparison=json.loads(record.read_bytes())
                        if comparison.get("hashes")==[item["source"],item["output"]]:
                            note+=f' · <a href="delta_v411/{name}/compare.png">Изменения силуэта в фазе {comparison["frame"]+1}</a>'
                if item.get("section"):
                    s=item["section"]
                    note+=f' · ошибка профиля спиц {s["prior_mae"]:.4f} → {s["mae"]:.4f}'
            if z.get("openings") and valid_openings(x):
                part=z["openings"]
                probe=root/"aperture_v531"/name/"compare.json"
                if probe.is_file():
                    review=json.loads(probe.read_bytes())
                    if (review["sources"]==[part["source"],part["output"]] and probe.with_suffix(".mp4").is_file()
                            and sha(probe.with_suffix(".mp4"))==review["sha256"]):
                        note+=f' · <a href="aperture_v531/{name}/compare.mp4">Проёмы крупным планом · 4 ракурса</a>'
                note+=f' · Проёмов в кузове {len(part["regions"])} · сохранено исходных граней {part["preserved"]} · <a href="{base}corrective.json">Проверка стенок</a>'
            if z.get("coverage") and valid_coverage(x):
                fit=z["coverage"]
                note+=f' · Подгонка по 32 ракурсам, смещение до {fit["maximum_px"]:.3f} пикселя'
                if fit.get("fixed"):note+=f' · Зафиксировано вершин с неизменной траекторией — {fit["fixed"]}'
                record=root/"delta_v495"/name/"compare.json"
                if record.is_file() and record.with_suffix(".png").is_file():
                    comparison=json.loads(record.read_bytes())
                    if comparison.get("hashes",[None])[-1]==x["glb"]:
                        note+=f' · <a href="delta_v495/{name}/compare.png">Сравнение с предыдущей сборкой в фазе {comparison["frame"]+1}</a>'
            if isinstance(z.get("surface_patch"),dict) and valid_surface_patch(x):
                patch=z["surface_patch"]
                if "orientation" in patch:
                    note+=f' · Поворот детали с сохранением всех {patch["vertices"]} вершин'
                if "rider" in patch:
                    note+=f' · Восстановлены тонкий контур и движение задней ноги'
                if "hoof" in patch:
                    hoof=patch["hoof"]
                    note+=f' · Копыто, ошибка высоты до {hoof["before"]["height_max"]:.2f} → {hoof["after"]["height_max"]:.2f} px'
                    note+=f' · IoU вокруг копыта {hoof["before"]["iou"]:.2%} → {hoof["after"]["iou"]:.2%}'
                if "fold" in patch:
                    note+=f' · Исправлена складка · затронуто вершин {patch["fold"]["affected"]}'
                if patch["protected"]:
                    note+=f' · Сохранено точек контура {patch["protected"]} из {patch["protected"]}'
                note+=f' · IoU участка {patch["before"]["iou"]:.2%} → {patch["after"]["iou"]:.2%}'
            note+=f' · <a href="{base}corrective.json">Поправки к шагу · {z["knots"]} опорных форм</a>'
            note+=f' · макс. смещение {last["maximum_px"]:.3f} пикс. · у земли {last["support_px"]:.3f} пикс.'
            if z.get("split"):note+=f' · добавлено вершин {z["split"]["inserted"]}'
        if x.get("oars") and (x.get("dense") or {}).get("rowing"):
            z=x["dense"]["rowing"]
            note+=f' · <a href="{base}oars.json">Вёсел {z["oars"]} · замеров {z["measurements"]}</a>'
            note+=f' · макс. зазор у борта {z["gap_max_px"]:.2f} пикс. · изгиб до {z["line_error_px"]:.5f} пикс.'
        if x["islands"]:
            n=sum(bool(part["removed"]) for part in x["islands"])
            note+=f' <a href="{base}islands.json">Убрано фрагментов · {n} из {len(x["islands"])}</a>'
        if x.get("repair"):
            record=x["repair"]
            note+=f' <a href="{base}repair.json">Перестройка · добавлено пикселей в просветах {record["filled_openings"]}</a>'
        if x["carried"]:
            z=x["carried"]
            note+=f' Корзина · пик пересечений с телом {z["max_pairs"][1]} · внутри {z["max_pairs"][2]}'
            if z["grip_worst_px"] is not None:
                note+=f' · макс. зазор у ладони {z["grip_worst_px"]:.2f} пикс.'
        scan=x.get("motion")
        high=""
        if scan:
            path=f'motion_checks/{x["glb"]}.json'
            links+=f' <a href="{path}">Шаг 1/128</a>'
            high=f'<small>×128 · {scan["hits"]} поз</small>'
            if scan["partial"]:high='<small>×128 · выборочно</small>'
            if scan["checks"]:
                note+=f'<br>Проверено в Blender {scan["checks"]} дополнительных положений. С пересечениями {scan["hits"]}.'
            if scan["positions"]:
                moments=", ".join(f"{p//128+1} + {p%128}/128" for p in scan["positions"][:3])
                note+=f' Фазы {moments}.'
            if scan["partial"]:note+=" Проверена выборка сигналов видеокарты."
        if x["regressions"]:
            note+="<br>Оставлена предыдущая версия. Причина — "+", ".join(x["regressions"])
        if note:note=f'<div class="note">{note}</div>'
        flag="risk" if (motion and motion_status(x)) or x["peak_pairs"] or bind_count!=0 or (x["dense"] and x["dense"]["peak"]) else "pass"
        return f'''<tr class="{"alt" if alternate else "main"}"><td>{name}<small>{tag}</small></td>
        <td>{a["mean"]:.2%}</td><td><strong>{b["mean"]:.2%}</strong></td>
        <td>{b["worst"]:.2%}<small>D{b["view"]:02} · фаза {1+b["phase"]}</small></td>
        <td>{b["bottom"]:.2%}</td><td>{b["rgb_mae"]:.2f}</td>
        <td class="{flag}">{x["peak_pairs"]}<small>{x["hits"]} / {x["samples"]}</small>{high}</td>
        <td>{b["keys_99"]} / {x["keys"]}</td><td>{links}{note}</td></tr>'''
    for name in order:
        records=models[name]
        rows.append(row(records[-1]))
        rows.extend(row(z,True) for z in reversed(records[:-1]))
    current=[models[k][-1] for k in order]
    count=len(current)
    mean=sum(z["after"]["mean"] for z in current)/max(1,count)
    passing=sum(z["after"]["mean"]>=.99 for z in current)
    clear_motion=sum(clean_motion(z) for z in current)
    dense_checked=sum((z.get("dense") or {}).get("substeps",0)>=16 for z in current)
    dense_clean=sum((z.get("dense") or {}).get("substeps",0)>=16 and clean_motion(z)
                    and z["topology"].get("rest_crossing_pairs")==0 for z in current)
    bind_checked=sum("rest_crossing_pairs" in z["topology"] for z in current)
    clear=sum(clean_motion(z) and z["topology"].get("rest_crossing_pairs")==0 for z in current)
    scan_summary=None
    scan_note=""
    if motion:
        scans=[r["motion"] for r in current if r.get("motion")]
        scan_summary=dict(models=len(scans),samples=sum(r["samples"] for r in scans),
              partial=sum(bool(r["partial"]) for r in scans),contacts=sum(r["hits"] for r in scans),
              confirmed=sum(bool(r["hits"]) for r in scans),checks=sum(r["checks"] for r in scans))
        clear_motion=sum(clean_motion(z) and not motion_status(z) for z in current)
        clear=sum(clean_motion(z) and not motion_status(z) and z["topology"].get("rest_crossing_pairs")==0 for z in current)
        scan_note=f"""<p>Дополнительная проверка движения с 128 отсчётами на фазу охватила {len(scans)} из {count} моделей и {scan_summary['samples']} положений.
        Blender подтвердил пересечения у {scan_summary['confirmed']} моделей в {scan_summary['contacts']} положениях.
        Моделей с выборочной проверкой сигналов видеокарты в Blender — {scan_summary['partial']}.
        В столбце «Пары» отметка ×128 показывает число положений с подтверждённым контактом.
        Счётчик чистых моделей учитывает только полностью проверенные сигналы.
        Между проверенными моментами могут остаться краткие пересечения.</p>"""
    keys=sum(z["keys"] for z in current)
    keys_99=sum(z["after"]["keys_99"] for z in current)
    pending=sorted(wanted-set(order))
    stamp=datetime.now().isoformat(" ",timespec="minutes")
    save(root/f"{label}.json",dict(time=stamp,baseline=baseline,versions=versions,candidates=candidates,mean=mean,over99=passing,clear=clear,clear_motion=clear_motion,bind_checked=bind_checked,
                                dense_checked=dense_checked,dense_clean=dense_clean,motion=scan_summary,
                                pending=pending,keys=keys,keys_99=keys_99,variants=dict(models)))
    highlight=""
    if (root/"highlights.mp4").is_file() and (root/"highlights.json").is_file():
        reel=json.loads((root/"highlights.json").read_bytes())
        if sha(root/"highlights.mp4")==reel["sha256"]:
            highlight=f'<p><a href="highlights.mp4">Первый общий ролик · {reel["frames"]/reel["fps"]:.1f} с</a></p>'
    selected={z["version"]+"/"+z["name"] for z in current}
    for manifest in sorted(root.glob("reel_*.json")):
        if not re.fullmatch(r"reel_[a-z][a-z0-9_]{0,40}",manifest.stem):continue
        film=manifest.with_suffix(".mp4")
        reel=json.loads(manifest.read_bytes())
        if not film.is_file() or sha(film)!=reel["sha256"]:continue
        title={"portals536":"Проёмы колесницы, газель и охотник с добычей · восемь направлений, спрайт и два экспорта",
               "guarded503":"Колесница с лучником, гоплит и шахтёр · исходник и два экспорта с восьми сторон",
               "support495":"Слон, дровосек и носильщик камня · подгонка контура дровосека по 32 ракурсам",
               "intervals480":"Слон, дровосек и носильщик камня · восемь направлений, спрайт и два экспорта",
               "folds465":"Носильщики, собиратель и пехотинец · восемь направлений, спрайт и два экспорта",
               "team421":"Парная упряжка и рыбак · восемь направлений, спрайт и два экспорта",
               "rims416":"Две колесницы и фаланга · восемь направлений, спрайт и два экспорта",
               "rim407":"Смещение обода · полный оборот с шести сторон",
               "sweep375":"Пять обновлённых моделей · восемь направлений, спрайт и два экспорта",
               "contours327":"Предыдущая подборка · шесть моделей",
               "rim330":"Колёса крупным планом · полный оборот",
               "carriages":"Колесницы · с первой сборкой",
               "archers":"Лучники · с предыдущей версией",
               "archers_atlas":"Лучники · после уточнения текстуры на 45 фазах",
               "baskets":"Корзины · с первой сборкой",
               "fine_lines":"Лучники · с первой сборкой",
               "carriers":"Переноска груза · с первой сборкой",
               "carrying91":"Носильщики · игровой спрайт и две версии шага",
               "contacts91":"Носильщики · пересечения подола в движении",
               "workers106":"Собиратель и фермеры · ходьба с прежней и уточнённой сеткой",
               "cargo132":"Шаг · носильщики камня, добычи и золота",
               "precise141":"Пехотинец с уточнённой сеткой и слон · проверка с восьми сторон",
               "shells142":"Проверка отделившихся фрагментов · исходник и две модели",
               "focus135":"Пехотинец и бронированный слон · проверка шага с восьми сторон",
               "steps115":"Шаг · исходник, скелет, скелет с уточнением формы",
               "rowing105":"Трирема · оригинал и две версии гребка с восьми сторон",
               "surfaces":"Движение и складки · с предыдущей версией",
               "difficult":"Сложные ракурсы · проверка после правок",
               "wheels":"Колесницы · с предыдущей версией"}.get(manifest.stem[5:],manifest.stem[5:])
        if manifest.stem in ("reel_sweep375","reel_rims416","reel_team421","reel_folds465","reel_intervals480","reel_support495","reel_guarded503","reel_portals536"):
            markers=[]
            seen=set()
            for item in reel["chapters"]:
                key=item["case"]
                if key in seen:continue
                seen.add(key)
                t=item["start"]/reel["fps"]
                markers.append(f'<a href="{film.name}#t={t:.2f}">{int(t)//60}:{int(t)%60:02} · '
                               f'{html.escape(key.split("/")[-1])}</a>')
            if not seen.issubset(selected):title+=" · другая подборка"
            highlight=(f'<p><a href="{film.name}">{title} · {reel["frames"]/reel["fps"]:.1f} с</a></p>'
                       f'<details><summary>Перейти к модели · {len(markers)}</summary>'
                       +"<br>".join(markers)+"</details>")+highlight
        elif re.fullmatch(r"reel_(roster|difficult)[0-9]*",manifest.stem):
            full=manifest.stem.startswith("reel_roster")
            title="Все модели" if full else "Худшие ракурсы и две соседние камеры"
            cases={entry["case"] for entry in reel["chapters"]}
            matched=cases==selected if full else cases.issubset(selected)
            if not matched:title+=" · предыдущая подборка"
            markers=[]
            seen=set()
            for item in reel["chapters"]:
                n=item["start"] if full else item.get("worst_frame")
                key=item["case"]
                if n is None or key in seen:continue
                seen.add(key)
                t=n/reel["fps"]
                start=t if full else max(0.,t-.5)
                markers.append(f'<a href="{film.name}#t={start:.2f}">{int(t)//60}:{int(t)%60:02} · '
                               f'{html.escape(key.split("/")[-1])} · D{item["view"]:02}</a>')
            highlight=(f'<p><a href="{film.name}">{title} · {reel["frames"]/reel["fps"]:.1f} с</a></p>'
                       f'<details><summary>Перейти к модели · {len(markers)}</summary>'
                       +"<br>".join(markers)+"</details>")+highlight
        else:
            highlight+=f'<p><a href="{film.name}">{title} · {reel["frames"]/reel["fps"]:.1f} с</a></p>'
    wheel_note=wheel_probes(root)
    if wheel_note:highlight=wheel_note+highlight
    if (root/"issues.mp4").is_file() and (root/"issues.json").is_file():
        reel=json.loads((root/"issues.json").read_bytes())
        if sha(root/"issues.mp4")==reel["sha256"]:
            markers=[]
            for item in reel["chapters"]:
                n=item.get("worst_frame")
                if n is None:continue
                second=n/reel["fps"]
                key=item["case"]
                when=int(second)
                markers.append(f'<a href="issues.mp4#t={max(0.,second-.5):.2f}">'
                               f'{when//60}:{when%60:02} · {html.escape(key)} · D{item["view"]:02}</a>')
            highlight+=f'<details><summary>Ранние проблемные места · {len(markers)} моделей</summary>'
            highlight+=f'<p><a href="issues.mp4">Весь ролик · {reel["frames"]/reel["fps"]:.1f} с</a></p>'
            highlight+='<p>Худший ракурс и два соседних. Ссылки открывают видео за полсекунды до худшей позы. '
            highlight+='Метки указывают время этой позы в конкретном варианте модели.</p>'+"<br>".join(markers)+"</details>"
    queue='<a href="pixels_v3/index.html">Ход фоновой очереди</a>' if (root/"pixels_v3/index.html").is_file() else ""
    if batch is not None:
        if not re.fullmatch(r"[a-z0-9_]+",batch):raise ValueError(batch)
        if (root/batch/"index.html").is_file():queue=f'<a href="{batch}/index.html">Дополнительная обработка</a>'
    doc=f"""<!doctype html><html lang="ru"><meta charset="utf-8"><title>Контроль ходьбы</title>
    <style>body{{margin:3vw;background:#101722;color:#f3f6f7;font:15px/1.5 Segoe UI,sans-serif}}
    h1{{font-size:30px;margin:6px 0}}strong,.pass{{color:#81e7c4}}.risk{{color:#ffb786}}
    section{{display:flex;flex-wrap:wrap;gap:40px;margin:20px 0}}section strong{{display:block;font-size:26px}}
    p{{max-width:1070px}}a{{color:#aedaff;margin-right:8px}}small,.note{{display:block;color:#a6bbc9;font-size:13px}}
    table{{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%}}
    th,td{{border-bottom:1px solid #293849;white-space:nowrap;text-align:right;padding:10px 8px}}
    th{{background:#213145;position:sticky;top:0}}td:first-child,td:last-child{{text-align:left}}
    .alt{{display:none;background:#172334}}#show:checked~table .alt{{display:table-row}}
    details{{margin:16px 0;max-width:1120px}}summary,label{{cursor:pointer}}</style>
    <body><small>Срез на {stamp} · {queue}</small>
    <h1>Проверка моделей в движении</h1>{highlight}
    <section><div>Собрано<strong>{count} / {len(wanted)}</strong></div>
    <div>Среднее по готовым<strong>{mean:.2%}</strong></div>
    <div>Силуэт от 99% в среднем<strong>{passing} / {count}</strong></div>
    <div>Чистая исходная поза и ходьба<strong>{clear} / {count}</strong></div></section>
    <p>Видео показывает оригинал, ночную сборку и текущий вариант. Сначала идут модели с самыми низкими
    оценками отдельного кадра. Для каждой взят последний проверенный вариант в указанном списке версий.
    Результаты экспериментов могут уступать предыдущим по отдельным показателям.
    Дополнительный проход заменяет основную строку только после сопоставления силуэта, цвета,
    пересечений и геометрии. Причины отклонения видны в раскрытых строках.</p>
    <p>Совпадение от 99% у {keys_99} из {keys} отдельных кадров. Исходная поза проверена у {bind_checked} из {count} моделей. Без пересечений в движении · {clear_motion} из {count}.</p>
    <p>Проверку в Blender с 16 отсчётами на фазу прошли {dense_checked} из {count} выбранных моделей.
    Из них у {dense_clean} нет пересечений на этой сетке времени и в покое.</p>
    {scan_note}
    <details><summary>Как читать таблицу</summary><p>Среднее и минимум IoU рассчитаны по всем фазам с 32 направлений.
    «Низ» показывает нижнюю треть в двух профилях. RGB показывает среднюю ошибку цвета от 0 до 255
    на общих пикселях. В столбце «Пары» указаны пиковое число пересекающихся пар треугольников и
    доля отсчётов с пересечениями в Blender. На фазу приходится четыре стандартных отсчёта.
    Для отдельных моделей ссылка «Проверка между кадрами» показывает результаты более частого контроля.
    В общий счётчик чистых моделей входит и эта проверка, если она проведена.
    Для части носильщиков отдельно проверены исходники D00, D01, D16 и D31. Подпись «Исходник»
    указывает на кадр с наибольшей долей пикселей, для которых на любой проверенной глубине
    расходятся минимум три другие исходные маски при допуске в пиксель. Эти пиксели входят в IoU.
    Кнопки «До» и «После» открывают худший кадр соответствующей версии, «Контакт» показывает ближайшую
    целую фазу к пику пересечений. Подробные данные доступны в <a href="{label}.json">JSON</a>.</p></details>
    <details><summary>Без проверенной сборки · {len(pending)}</summary>{html.escape(', '.join(pending))}</details>
    <input id="show" type="checkbox"><label for="show"> Показать предыдущие эксперименты</label>
    <table><thead><tr><th>Модель</th><th>До</th><th>После</th><th>Мин.</th><th>Низ</th><th>RGB</th>
    <th>Пары</th><th>Кадры ≥99%</th><th>Материалы</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
    </body></html>"""
    tmp=root/f"{label}.tmp"
    tmp.write_text(doc,encoding="utf-8")
    tmp.replace(root/f"{label}.html")
    print(root/f"{label}.html",count,mean,passing,clear,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("versions",nargs="+",help="Earlier versions first")
    parser.add_argument("--candidates",nargs="+",default=[])
    parser.add_argument("--batch")
    parser.add_argument("--motion",action="store_true",help="Require high-rate scans for new selections and show confirmed transient contacts")
    parser.add_argument("--baseline",help="Recheck the signed choices of an earlier review before adding candidates")
    parser.add_argument("--snapshot",help="Save review_NAME.html and its JSON separately from the live queue")
    args=parser.parse_args()
    build(args.versions,args.candidates,args.batch,args.snapshot,args.baseline,args.motion)
