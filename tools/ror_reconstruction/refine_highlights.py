"""Cut full cycles from verified comparison films and decode the combined result."""
import argparse
import json
import subprocess
from night_worker import save,sha
from refine_source import ROOT,output_folder
from refine_suite import verified


def ranges_for(data,directions,issues):
    video=data["video"]
    starts=video["starts"]
    boundaries=sorted([*starts.values(),video["frames"]])
    if issues:
        view=data["after"]["view"]
        directions=[(view-1)%32,view,(view+1)%32]
    ranges=[]
    for d in dict.fromkeys(directions):
        first=starts[str(d)]
        last=boundaries[boundaries.index(first)+1]
        if last-first not in (data["registration"]["period"],2*data["registration"]["period"]):
            raise ValueError("Incomplete cycle")
        ranges.append((first,last,d))
    return sorted(ranges)


def build(cases,directions=(0,10,8,16),issues=False):
    folder=ROOT/"experiments"
    inputs=[]
    sections=[]
    chapters=[]
    total=0
    for i,case in enumerate(cases):
        path=output_folder(*case.split("/"))
        if not verified(path):
            raise ValueError(f"Unverified review for {case}")
        data=json.loads((path/"report.json").read_bytes())
        ranges=ranges_for(data,directions,issues)
        inputs.extend(["-threads","1","-i",str(path/"compare.mp4")])
        tests=[]
        for first,last,d in ranges:
            tests.append(f"between(n,{first},{last-1})")
            period=data["registration"]["period"]
            worst=total+data["after"]["phase"]*((last-first)//period) if d==data["after"]["view"] else None
            chapters.append(dict(case=case,view=d,start=total,count=last-first,worst_frame=worst,
                                 video_sha256=data["hashes"]["compare.mp4"]))
            total+=last-first
        sections.append(f"[{i}:v]select='{'+'.join(tests)}',setpts=N/(30*TB)[v{i}]")
    labels="".join(f"[v{i}]" for i in range(len(cases)))
    sections.append(f"{labels}concat=n={len(cases)}:v=1:a=0[v]")
    title="issues" if issues else "highlights"
    tmp=folder/f"{title}.build.mp4"
    out=folder/f"{title}.mp4"
    subprocess.run(["ffmpeg","-v","error","-y",*inputs,"-filter_complex_threads","1",
                    "-filter_complex",";".join(sections),"-map","[v]","-r","30","-an","-c:v","h264_nvenc",
                    "-preset","p4","-tune","hq","-rc","vbr","-cq","15","-b:v","0","-pix_fmt","yuv420p",
                    "-movflags","+faststart",str(tmp)],check=True)
    count=subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-count_frames",
                                   "-show_entries","stream=nb_read_frames","-of","csv=p=0",str(tmp)],text=True)
    if int(count)!=total:
        raise ValueError(f"Decoded {count} of {total} frames")
    tmp.replace(out)
    save(folder/f"{title}.json",dict(frames=total,fps=30,chapters=chapters,sha256=sha(out)))
    print(out,total,total/30)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cases",nargs="+",help="version/unit")
    parser.add_argument("--issues",action="store_true",help="Worst direction and both neighbors, separate reel")
    args=parser.parse_args()
    build(args.cases,issues=args.issues)