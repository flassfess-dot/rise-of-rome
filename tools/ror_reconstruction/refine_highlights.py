"""Cut full cycles from verified comparison films and decode the combined result."""
import argparse
import json
import subprocess
from night_worker import save,sha
from refine_source import ROOT,output_folder
from refine_suite import verified


def encoder_environment():
    import os
    return {k:v for k,v in os.environ.items() if k!="CUDA_VISIBLE_DEVICES"}


def reel_name(title,issues):
    import re
    if title is None:return "issues" if issues else "highlights"
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,40}",title):raise ValueError("Invalid reel name")
    # Keep arbitrary names away from review.json and queue manifests.
    return "reel_"+title


def ranges_for(data,directions,issues):
    video=data["video"]
    starts={str(k):v for k,v in video["starts"].items()}
    boundaries=sorted([*starts.values(),video["frames"]])
    if issues:
        view=data["after"]["view"]
        directions=[(view-1)%32,view,(view+1)%32]
    ranges=[]
    for d in dict.fromkeys(directions):
        if str(d) not in starts:raise ValueError(f"D{d:02} missing from comparison. Available views {list(starts)}")
        first=starts[str(d)]
        last=boundaries[boundaries.index(first)+1]
        if last-first not in (data["registration"]["period"],2*data["registration"]["period"]):
            raise ValueError("Incomplete cycle")
        ranges.append((first,last,d))
    return sorted(ranges)


def compare_versions(case,prior,data,directions,temp):
    """Render the two signed GLBs against the same source, camera and timeline."""
    import numpy as np
    from night_hull import native
    from night_review import playback
    from refine_export import film
    from refine_source import ASSETS,PixelCentre,discover
    current=output_folder(*case.split("/"))
    earlier=output_folder(*prior.split("/"))
    if not verified(earlier) or earlier==current:
        raise ValueError(f"Bad prior {prior}")
    previous=json.loads((earlier/"report.json").read_bytes())
    for k in ("name","registration","angle","previous_hash"):
        if previous[k]!=data[k]:raise ValueError(f"Cannot compare {case} and {prior}, different {k}")
    seq=PixelCentre(discover(ASSETS)[data["name"]])
    if json.loads(json.dumps(seq.manifest()))!=data["registration"]:raise ValueError("Source changed")
    scores=[]
    play=[]
    for src in (earlier,current):
        scores.append(np.asarray(json.loads((src/"scores.json").read_bytes())["values"])[:,:,1])
        play.append(playback(src/"walk.glb"))
    temp.mkdir()
    video=film(native(ROOT),seq,data["angle"],*play,np.stack(scores,2),temp,
               lambda msg:print(case,msg,flush=True),directions)
    return dict(data,video=video),dict(prior=prior,prior_glb=previous["hashes"]["walk.glb"],
                                       current_glb=data["hashes"]["walk.glb"])


def selection(review,worst=0):
    """Select the actual accepted GLBs, skipping rejected alternatives."""
    if review.get("pending") or not review.get("variants"):raise ValueError("Incomplete review")
    rows=[]
    for name,variants in review["variants"].items():
        row=variants[-1]
        if row["name"]!=name or row.get("regressions"):raise ValueError("Unverified selection")
        rows.append(row)
    if not 0<=worst<=len(rows):raise ValueError("Invalid worst count")
    if worst:
        rows=sorted(rows,key=lambda a:(a["after"]["worst"],a["name"]))[:worst]
    else:
        rows.sort(key=lambda a:a["name"])
    return [r["version"]+"/"+r["name"] for r in rows]


def build(cases,directions=(0,10,8,16),issues=False,title=None,priors=None):
    if priors is not None and (len(priors)!=len(cases) or issues or title is None):
        raise ValueError("Prior comparisons need a separate title, explicit pairs and common directions")
    if priors is None:return assemble(cases,directions,issues,title)
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from night_worker import throttle
    throttle(2)
    with TemporaryDirectory(dir=ROOT) as temp:
        return assemble(cases,directions,issues,title,priors,Path(temp))


def assemble(cases,directions,issues,title,priors=None,temp=None):
    folder=ROOT/"experiments"
    title=reel_name(title,issues)
    inputs=[]
    sections=[]
    chapters=[]
    total=0
    for i,case in enumerate(cases):
        path=output_folder(*case.split("/"))
        if not verified(path):
            raise ValueError(f"Unverified review for {case}")
        data=json.loads((path/"report.json").read_bytes())
        origin=dict(video_sha256=data["hashes"]["compare.mp4"])
        if priors is not None:
            data,origin=compare_versions(case,priors[i],data,directions,temp/str(i))
            path=temp/str(i)
        ranges=ranges_for(data,directions,issues)
        inputs.extend(["-threads","1","-i",str(path/"compare.mp4")])
        tests=[]
        for first,last,d in ranges:
            tests.append(f"between(n,{first},{last-1})")
            period=data["registration"]["period"]
            worst=total+data["after"]["phase"]*((last-first)//period) if d==data["after"]["view"] else None
            chapters.append(dict(case=case,view=d,start=total,count=last-first,worst_frame=worst,
                                 **origin))
            total+=last-first
        sections.append(f"[{i}:v]select='{'+'.join(tests)}',setpts=N/(30*TB)[v{i}]")
    labels="".join(f"[v{i}]" for i in range(len(cases)))
    sections.append(f"{labels}concat=n={len(cases)}:v=1:a=0[v]")
    tmp=folder/f"{title}.build.mp4"
    out=folder/f"{title}.mp4"
    subprocess.run(["ffmpeg","-v","error","-y",*inputs,"-filter_complex_threads","1",
                    "-filter_complex",";".join(sections),"-map","[v]","-r","30","-an","-c:v","h264_nvenc",
                    "-preset","p4","-tune","hq","-rc","vbr","-cq","15","-b:v","0","-pix_fmt","yuv420p",
                    "-movflags","+faststart",str(tmp)],check=True,
                   env=encoder_environment())
    count=subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-count_frames",
                                   "-show_entries","stream=nb_read_frames","-of","csv=p=0",str(tmp)],text=True)
    if int(count)!=total:
        raise ValueError(f"Decoded {count} of {total} frames")
    tmp.replace(out)
    save(folder/f"{title}.json",dict(frames=total,fps=30,chapters=chapters,sha256=sha(out)))
    print(out,total,total/30)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cases",nargs="*",help="version/unit")
    parser.add_argument("--issues",action="store_true",help="Worst direction and both neighbors, separate reel")
    parser.add_argument("--title",help="Additional reel under reel_NAME, preserves both default movies")
    parser.add_argument("--directions",type=int,nargs="+",choices=range(32))
    parser.add_argument("--prior",nargs="+",help="Render a matching earlier version/unit for each case")
    parser.add_argument("--review",help="Render all accepted cases from review_NAME.json")
    parser.add_argument("--worst",type=int,default=0,help="Limit a review to this many lowest minimum scores")
    args=parser.parse_args()
    if args.review:
        import re
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,40}",args.review):parser.error("Invalid snapshot")
        if args.cases or args.prior or not args.title:parser.error("Use --review with a separate --title only")
        args.cases=selection(json.loads((ROOT/"experiments"/("review_"+args.review+".json")).read_bytes()),args.worst)
        if args.worst:args.issues=True
    elif args.worst or not args.cases:parser.error("Specify individual cases or --review")
    if args.directions and args.issues:parser.error("--issues determines the directions")
    build(args.cases,directions=args.directions or (0,10,8,16),issues=args.issues,title=args.title,priors=args.prior)