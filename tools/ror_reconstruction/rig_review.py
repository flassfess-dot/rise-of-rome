"""Measure and display the mesh-sequence reference and the skinned GLB at the same time and angle."""
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from film_cycle import ACCENT, INK, MUTED, backdrop, contact_shadow, floor_marks, projection, typeface
from measure_cycle import measure

SIZE=(1920,1080)
METHODS=("Покадровая модель","Модель со скелетом")
VIEW_NAMES={0:"Спереди",45:"Три четверти",90:"В профиль",180:"Сзади",270:"В профиль"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compare(cycle, rig):
    original=cycle/"rendered"
    current=rig/"rendered"
    reference, camera=load(original/"render.json"),load(current/"render.json")
    for key in ("frames","directions","frame_ms","width","height","elevation","center_m","ortho_scale_m",
                "orbit_cycles","orbit_frames","movie_fps"):
        if reference[key]!=camera[key]:
            raise ValueError(f"Different review camera or timing: {key}")
    quality=measure(cycle,current,rig/"silhouettes.json")
    old_quality=load(cycle/"quality.json")
    scores=np.empty((camera["frames"],camera["directions"]))
    color_mae=np.empty_like(scores)
    for (phase,view),_ in np.ndenumerate(scores):
        name=Path(f"{phase:02}")/f"{view:02}.png"
        with Image.open(original/name) as a, Image.open(current/name) as b:
            left,right=np.asarray(a.convert("RGBA")),np.asarray(b.convert("RGBA"))
        aa,bb=left[:,:,3]>127,right[:,:,3]>127
        scores[phase,view]=np.count_nonzero(aa & bb)/np.count_nonzero(aa | bb)
        opaque=(left[:,:,3]>245)&(right[:,:,3]>245)
        color_mae[phase,view]=np.abs(left[opaque,:3].astype(np.int16)-right[opaque,:3].astype(np.int16)).mean()
    feet0,feet1=np.asarray(reference["feet_m"]),np.asarray(camera["feet_m"])
    support=np.argmin(feet0[:,:,2],axis=1)
    delta=feet1[np.arange(len(feet1)),support]-feet0[np.arange(len(feet0)),support]
    report={"paired_key_renders":int(scores.size),"mean_pair_iou":float(scores.mean()),
            "min_pair_iou":float(scores.min()),"worst_phase_source_view":list(map(int,np.unravel_index(scores.argmin(),scores.shape))),
            "per_phase_mean_pair_iou":scores.mean(axis=1).tolist(),
            "mesh_sequence_game_iou":old_quality["fixed_projection_mean_iou"],"skin_game_iou":quality["fixed_projection_mean_iou"],
            "opaque_rgb_mae_0_to_255":float(color_mae.mean()),
            "stance_sole_height_mae_mm":float(np.abs(delta[:,2]).mean()*1000),
            "stance_sole_center_xy_mae_mm":float(np.linalg.norm(delta[:,:2],axis=1).mean()*1000),
            "seam_last_to_first_change":{"mesh_sequence":old_quality["seam_last_to_first_change"]["model"],
                                         "skin":quality["seam_last_to_first_change"]["model"]},
            "source_bytes":(cycle/"walk.glb").stat().st_size,"skin_bytes":(rig/"villager-rig.glb").stat().st_size,
            "clipped_key_views":quality["clipped_views"]}
    (rig/"comparison.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(f"{scores.size} paired poses and angles, silhouette IoU {scores.mean():.5f}",flush=True)
    return report


def make_movie(cycle, rig, ffmpeg):
    sources=[cycle/"rendered",rig/"rendered"]
    cameras=[load(src/"render.json") for src in sources]
    cam=cameras[0]
    cfg=load(cycle/"cycle-input.json")["preset"]
    template=load(cycle/"movie.json")
    count,dt,fps=cam["frames"],cam["frame_ms"]/1000,cam["movie_fps"]
    duration=count*dt
    elev=cam["elevation"]
    ground=cfg["ground_z"]*cfg["meters_per_pixel"]
    base=backdrop().resize(SIZE,Image.Resampling.BICUBIC)
    title,headline,sub,small=typeface(48,True),typeface(31),typeface(29,True),typeface(24)
    def header(im,note):
        d=ImageDraw.Draw(im)
        d.text((72,54),"Ходьба крестьянина",font=title,fill=INK,anchor="lm")
        d.text((SIZE[0]-72,57),note,font=headline,fill=ACCENT,anchor="rm")
        d.line((72,104,SIZE[0]-72,104),fill=(65,77,80),width=1)
    def azimuth(deg):
        angle=f"{deg:g}°".replace(".",",")
        name=VIEW_NAMES.get(deg)
        return f"{name}  ·  {angle}" if name else angle
    def vertex_project(yaw, height, origin):
        return projection(yaw,elev,height/cam["ortho_scale_m"],origin,cam["center_m"][2])
    def view_id(deg):
        return (cfg["front_index"]+round(deg*cam["directions"]/360))%cam["directions"]
    def draw_figure(im, method, phase, yaw, origin, height, name):
        proj=vertex_project(yaw,height,origin)
        contact_shadow(im,proj,cameras[method]["feet_m"][phase],ground,height/cam["ortho_scale_m"])
        width=round(cam["width"]*height/cam["height"])
        with Image.open(sources[method]/name) as raw:
            rgba=raw.resize((width,height),Image.Resampling.LANCZOS)
        im.paste(rgba,(round(origin[0]-width/2),round(origin[1]-height/2)),rgba.getchannel("A"))
        return proj

    def overlay(im,phase,proj):
        rods=Image.new("RGBA",im.size)
        draw=ImageDraw.Draw(rods)
        for name,(a,b) in zip(cameras[1]["bone_names"],cameras[1]["bone_segments_m"][phase]):
            p,q=proj(*a),proj(*b)
            color=(110,218,216,205) if name.startswith("Skirt") else (255,223,150,224)
            draw.line((p,q),fill=(19,26,32,175),width=7)
            draw.line((p,q),fill=color,width=3)
            draw.ellipse((p[0]-3.4,p[1]-3.4,p[0]+3.4,p[1]+3.4),fill=color,outline=(42,43,41,230),width=1)
        im.paste(rods,(0,0),rods)

    def paired(phase,yaw,section,orbit_frame=None):
        im=base.copy()
        if section=="normal":
            note=f"{azimuth(yaw)}    ·    Игровой темп ×1"
        elif section=="bones":
            note="Движение костей  ·  ×0,5"
        else:
            note="Круговой обзор  ·  ×0,5"
        header(im,note)
        height=845
        for method,center_x in enumerate((495,1425)):
            # Local panels give both versions identical floor parallax, lighting and framing.
            bounds=(center_x-441,122,center_x+441,930)
            tile=im.crop(bounds)
            origin=(441,388)
            if orbit_frame is None:
                name=Path(f"{phase:02}")/f"{view_id(yaw):02}.png"
            else:
                travel=template["tracking_shot_speed_m_per_game_second"]*duration*cam["orbit_cycles"]
                fraction=orbit_frame/cam["orbit_frames"]
                follow=travel*(.75*fraction+.125)
                offset=follow-travel*fraction
                density=height/cam["ortho_scale_m"]
                dy=-density*math.sin(math.radians(elev))*math.cos(math.radians(yaw))*offset
                proj=vertex_project(yaw,height,(origin[0],origin[1]-dy))
                floor_marks(tile,proj,follow,ground)
                origin=proj(0,offset,cam["center_m"][2])
                name=Path("orbit")/f"{orbit_frame:04}.png"
            proj=draw_figure(tile,method,phase,yaw,origin,height,name)
            if section=="bones" and method==1:
                overlay(tile,phase,proj)
            im.paste(tile,bounds[:2])
            ImageDraw.Draw(im).text((center_x,976),METHODS[method],fill=INK,font=sub,anchor="mm")
        ImageDraw.Draw(im).line((960,155,960,919),fill=(59,69,74),width=1)
        if section=="orbit":
            ImageDraw.Draw(im).text((960,1023),f"Азимут камеры  {round(yaw)%360}°",fill=MUTED,font=small,anchor="mm")
        return im

    def gallery(phase,angles):
        im=base.copy()
        header(im,f"Все {cam['directions']} ракурса  ·  ×0,5")
        d=ImageDraw.Draw(im)
        d.line((70,548,1850,548),fill=(58,69,72),width=1)
        for method,center_y in enumerate((324,778)):
            d.multiline_text((74,center_y-29),"Покадровая\nмодель" if method==0 else "Модель со\nскелетом",
                             font=small,fill=INK,spacing=4)
            for x,angle in zip((443,842,1241,1640),angles):
                name=Path(f"{phase:02}")/f"{view_id(angle):02}.png"
                draw_figure(im,method,phase,angle,(x,center_y),455,name)
                if method==1:
                    d.text((x,1021),azimuth(angle),font=small,fill=MUTED,anchor="mm")
        return im

    two_cycles=round(2*duration*fps)
    slow=template["slow_frames_per_group"]
    bones_frames=round(4*duration*fps)
    groups=template["slow_angle_groups"]
    with TemporaryDirectory(dir=rig) as tmp:
        movie=Path(tmp)/"walk-rig-comparison.mp4"
        command=[ffmpeg,"-hide_banner","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s","1920x1080",
                 "-r",str(fps),"-i","pipe:0","-an","-c:v","libx264","-threads","4","-preset","fast",
                 "-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",str(movie)]
        with subprocess.Popen(command,stdin=subprocess.PIPE) as enc:
            def play(frames,cycles,draw):
                cached={}
                for frame in range(frames):
                    phase=frame*cycles*count//frames%count
                    if phase not in cached:
                        cached[phase]=draw(phase).tobytes()
                    enc.stdin.write(cached[phase])
            for angle in template["fixed_angles"]:
                play(two_cycles,2,lambda p:paired(p,angle,"normal"))
            for group in groups:
                play(slow,1,lambda p:gallery(p,group))
            for f in range(cam["orbit_frames"]):
                phase=f*count*cam["orbit_cycles"]//cam["orbit_frames"]%count
                enc.stdin.write(paired(phase,360*f/cam["orbit_frames"],"orbit",f).tobytes())
            play(bones_frames,2,lambda p:paired(p,45,"bones"))
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError("FFmpeg could not finish the comparison video")
        movie.replace(rig/movie.name)
    frames=[len(template["fixed_angles"])*two_cycles,len(groups)*slow,cam["orbit_frames"],bones_frames]
    report={"fps":fps,"size":SIZE,"seconds":sum(frames)/fps,"section_frames":frames,
            "normal_angles":template["fixed_angles"],"slow_groups":groups,"overlay_azimuth":45}
    (rig/"movie.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(rig/"walk-rig-comparison.mp4",flush=True)
