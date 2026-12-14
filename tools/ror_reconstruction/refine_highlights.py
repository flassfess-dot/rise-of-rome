"""Cut full cycles from verified comparison films and decode the combined result."""
import argparse
import json
import subprocess
from night_worker import save,sha
from refine_source import ROOT,output_folder
from refine_suite import verified


def build(cases,directions=(0,10,8,16)):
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
        video=data["video"]
        ranges=[]
        starts=video["starts"]
        boundaries=sorted([*starts.values(),video["frames"]])
        for d in directions:
            first=starts[str(d)]
            last=boundaries[boundaries.index(first)+1]
            if last-first not in (data["registration"]["period"],2*data["registration"]["period"]):
                raise ValueError("Incomplete cycle")
            ranges.append([first,last])
        inputs.extend(["-threads","1","-i",str(path/"compare.mp4")])
        tests=[]
        for first,last in sorted(ranges):
            tests.append(f"between(n,{first},{last-1})")
            chapters.append(dict(case=case,view=next(int(k) for k,v in starts.items() if v==first),
                                 start=total,count=last-first))
            total+=last-first
        sections.append(f"[{i}:v]select='{'+'.join(tests)}',setpts=N/(30*TB)[v{i}]")
    labels="".join(f"[v{i}]" for i in range(len(cases)))
    sections.append(f"{labels}concat=n={len(cases)}:v=1:a=0[v]")
    tmp=folder/"highlights.build.mp4"
    out=folder/"highlights.mp4"
    subprocess.run(["ffmpeg","-v","error","-y",*inputs,"-filter_complex_threads","1",
                    "-filter_complex",";".join(sections),"-map","[v]","-r","30","-an","-c:v","h264_nvenc",
                    "-preset","p4","-tune","hq","-rc","vbr","-cq","15","-b:v","0","-pix_fmt","yuv420p",
                    "-movflags","+faststart",str(tmp)],check=True)
    count=subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-count_frames",
                                   "-show_entries","stream=nb_read_frames","-of","csv=p=0",str(tmp)],text=True)
    if int(count)!=total:
        raise ValueError(f"Decoded {count} of {total} frames")
    tmp.replace(out)
    save(folder/"highlights.json",dict(frames=total,fps=30,chapters=chapters,sha256=sha(out)))
    print(out,total,total/30)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cases",nargs="+",help="version/unit")
    build(parser.parse_args().cases)