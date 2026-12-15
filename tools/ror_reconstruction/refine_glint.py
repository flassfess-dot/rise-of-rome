"""Directional lighting probe for a rigid spoke assembly in a registered camera."""
import json
import numpy as np
from scipy.optimize import least_squares


import argparse
import subprocess

from PIL import Image,ImageDraw
from scipy.spatial import cKDTree

from night_hull import render,native
from night_review import font,playback
from night_worker import save,sha,throttle
from refine_fit import Skin
from refine_highlights import encoder_environment
from refine_rim_review import focus
from refine_rolling import controls
from refine_source import ASSETS,ROOT,PixelCentre,discover,output_folder
from rig_gltf import read_mesh

NAME="chariot_archer"
DEVELOPMENT=[0,31,2,16,15,18,28,12,4,20]
TEST=[1,3,14,17,19,30]
TRAIN=[0,16,2,18]


def capture(src,seq,views):
    """Render material channels at the same sample locations used by the color pass."""
    name=NAME
    o=seq.orbit
    def read(n):return json.loads((src/(n+".json")).read_bytes())
    meta=read("corrective")["attachment"]["rim"]
    metrics=read("wheels")["source"]
    report=read("report")
    assert sha(src/"walk.glb")==report["hashes"]["walk.glb"]
    sk=Skin.load(src/"skin.npz")
    v,N,f,uv,rgb=read_mesh(src/"walk.glb")
    X,F,UV,tex,_=playback(src/"walk.glb")
    lib=native(ROOT)
    scale=o.meters_per_pixel
    v=v/scale
    n=len(v)
    dist,weld=cKDTree(np.load(src/"surface.npz")['v']).query(v)
    assert dist.max()<=.0004
    weights=np.zeros(n)
    T=np.zeros_like(v)
    joints=controls(sk)
    phi=np.radians(metrics["phase"]+report["bind"]*metrics["step"])
    sector=2*np.pi/metrics["spokes"]
    for j in joints:
        sel=sk.ids[weld,0]==j
        vec=v[sel]-sk.joints[j]
        r=np.linalg.norm(vec[:,1:],axis=-1)
        q=np.clip((r-7.)/meta["fade"],0.,1.)
        vec[:,1:]-=(q*q*(3.-2.*q))[:,None]*np.array(meta['shift'])
        angle=np.arctan2(vec[:,2],vec[:,1])
        center=phi+sector*np.rint((angle-phi)/sector)
        r=np.linalg.norm(vec[:,1:],axis=-1)
        T[sel,1]=np.cos(center)
        T[sel,2]=np.sin(center)
        weights[sel]=np.clip((r-7.5)/3,0.,1.)*np.clip((41.3-r)/3.2,0.,1.)
    assert np.allclose(sk.world[:,joints[0]],sk.world[:,joints[1]],atol=1.e-6)
    lookup=np.asarray([[[0,0,0],[255,0,0]],[[0,255,0],[255,255,0]]],np.uint8)
    frames=[]
    labels=[]
    for d in views:
        a=o.basis(d,30)
        l,t,right,bottom=focus(name,o,d)
        crop=np.s_[t:bottom,l:right]
        print("Rendering",d,flush=True)
        for p,x in enumerate(X):
            orig=np.asarray(seq.frame(d,p))[crop]
            V=x/scale@a.T
            V[:,:2]+=o.anchor
            model=render(lib,V,F,UV,tex,o.canvas_size)[crop]
            assert model.shape==orig.shape==(120,120,4)
            exposure=sk.world[p,joints[0]].T@a.T
            normals=N@exposure
            tangent=T@exposure
            attrib=np.column_stack([weights,(tangent+1.)*.5,(normals+1.)*.5,weights]).astype(np.float32)
            channels=[]
            for i in [0,2,4,6]:
                out=render(lib,V,F,np.ascontiguousarray(attrib[:,i:i+2]),lookup,o.canvas_size)[crop]
                assert np.array_equal(model[:,:,3],out[:,:,3])
                channels.append(out[:,:,:2])
            frames.append(np.dstack([model,orig,*channels]))
            labels.append([d,p])
    return np.stack(frames),np.asarray(labels)


def inputs(src,seq,views,cache):
    expected=np.array([(d,p) for d in views for p in range(seq.period)])
    if cache:
        with np.load(output_folder(cache,NAME)/"inputs.npz") as pack:
            if str(pack["glb"])!=sha(src/"walk.glb"):raise ValueError("GLB mismatch")
            data,labels=pack["data"],pack["labels"]
    else:
        data,labels=capture(src,seq,views)
    if not np.array_equal(expected,labels) or data.shape!=(len(expected),120,120,16):
        raise ValueError("Incorrect framing or cadence")
    return data,labels


def unit(vec):
    return vec/np.maximum(np.linalg.norm(vec,axis=-1,keepdims=True),1.e-6)


def light(rgb,params,tangent,normal,axle):
    """Linear-light diffuse plus an anisotropic lobe aligned with the actual spokes."""
    dx,dy,ambient,diffuse,along,across,exponent=params[:7]
    h=unit(np.array([dx,-dy,1.]))
    l=2.*h[2]*h-[0.,0.,1.]
    strength=np.maximum(0.,normal@l)
    axial=np.maximum(0.,1.-(tangent@h)**2)**along
    facing=np.maximum(0.,normal@h)**across
    direct=np.maximum(0.,axle@l)**exponent
    reflection=(axial*facing*direct)[:,None]*params[7:]
    # Retain the incoming baked light outside of the direct beam.
    mix=np.sqrt(np.clip(direct,0.,1.))[...,None]
    base=(rgb/255.)**2.2
    linear=base*(1.+mix*((ambient+diffuse*strength)[:,None]-1.))+reflection
    return 255.*np.clip(linear,0.,1.)**(1./2.2)


def solve(pixels):
    rgb=pixels[:,:3].astype(float)
    ref=pixels[:,4:7].astype(float)
    weight=pixels[:,8:9].astype(float)/255.
    t=unit(pixels[:,9:12]/127.5-1.)
    n=unit(pixels[:,12:15]/127.5-1.)
    axle=pixels[:,16:19]
    def penalty(x):
        return (rgb+weight*(light(rgb,x,t,n,axle)-rgb)-ref).flatten()
    values=[]
    for dx in [-.15,.12]:
        initial=[dx,.2,.6,.7,24.,1.,3.,1.,.51,.15]
        fit=least_squares(penalty,initial,loss="soft_l1",f_scale=9.,max_nfev=60,
           bounds=([-.6,-.4,.3,.02,.1,.02,.05,.01,.001,.0001],[.6,.5,1.4,2.,140.,24.,16.,5.,3.,1.5]))
        values.append((fit.cost,fit.x))
    return min(values,key=lambda a:a[0])[1]


def shade(frame,params,face):
    """Only rasterized mesh channels are available to the shader."""
    if frame.shape[-1]!=12:raise ValueError("Expected RGBA, mask, tangent, normal and mask copy")
    if not np.array_equal(frame[...,4],frame[...,11]):raise ValueError("Inconsistent material")
    output=frame[:,:,:4].copy()
    ids=frame[:,:,4]>0
    active=frame[ids]
    rgb=active[:,:3].astype(float)
    w=active[:,4:5]/255.
    target=light(rgb,params,unit(active[:,5:8]/127.5-1.),unit(active[:,8:11]/127.5-1.),face)
    output[ids,:3]=np.rint(rgb+w*(target-rgb)).clip(0,255).astype(np.uint8)
    return output


def evaluate(seq,data,labels,params=None):
    """Fit on even phases from four directions, or run the frozen model on unseen views."""
    directions,phase=labels.T
    chosen=np.isin(directions,TRAIN)
    training=chosen&(phase%2==0)
    active=(data[:,:,:,8]>127)&(data[:,:,:,3]>127)&(data[:,:,:,7]>127)
    axes=np.stack([seq.orbit.basis(d,30)[:,0] for d in directions])
    axes*=np.sign(axes[:,2:3])
    if params is None:
        train_ids=np.where(training)[0][np.where(active[training])[0]]
        inputs=np.column_stack([data[training][active[training]],axes[train_ids]])
        params=solve(inputs[np.random.default_rng(42).choice(len(inputs),min(10000,len(inputs)),replace=False)])
    elif np.any(np.isin(directions,DEVELOPMENT)):
        raise ValueError("Validation must be independent of development views")
    visible=np.concatenate([data[:,:,:,:4],data[:,:,:,8:]],axis=3)
    out=np.stack([shade(frame,params,axis) for frame,axis in zip(visible,axes)])
    assert np.array_equal(out[:,:,:,3],data[:,:,:,3])
    assert np.array_equal(out[data[:,:,:,8]==0],data[:,:,:,:4][data[:,:,:,8]==0])
    stats={}
    def report(key,use):
        before=data[use][active[use]]
        after=out[use][active[use]]
        ref=before[:,4:7].astype(float)
        results=np.array([before[:,:3],after[:,:3]],dtype=float)
        mae=np.abs(results-ref).mean((1,2))
        rmse=np.mean(np.square(results-ref),axis=(1,2))**.5
        luma=np.stack([ref,*results])@[.2126,.7152,.0722]
        p90=np.percentile(luma,90,axis=1)
        stats[str(key)]=dict(samples=len(before),mae=mae.tolist(),rmse=rmse.tolist(),p90=p90.tolist())
        print(key,len(before),mae.round(3),rmse.round(3),p90.round(1),flush=True)
    if np.any(training):
        report("train",training)
        report("other_phases",chosen&~training)
    report("other_directions",~chosen)
    for d in np.unique(directions):report(int(d),directions==d)
    return params,stats,out


def panel(images,d,p,mae):
    im=Image.new("RGB",(1440,640),"#0d1620")
    pen=ImageDraw.Draw(im)
    pen.text((28,20),"Блики на спицах   /   Проверка освещения","#eef3f6",font(27,True))
    pen.text((1412,24),f"D{d:02}     /     Фаза {p+1:02} из 45     /     10 фаз в секунду","#abd3e4",font(21),anchor="ra")
    pen.line((28,67,1412,67),"#344353")
    accent="#7ee7c0" if mae[1]<=mae[0] else "#ffad80"
    for i,img in enumerate(images):
        center=240+480*i
        pic=Image.fromarray(img).resize((456,456),Image.Resampling.BICUBIC)
        im.paste(pic,(center-228,82),pic)
        pen.text((center,565),["Оригинал","Модель","Модель со светом"][i],
                 ["#eef3f6","#abd3e4",accent][i],font(24,True),anchor="mm")
        note="Контрольный ракурс" if d in TEST else "Ракурс для подбора света"
        if i:note=f"Средняя ошибка RGB на спицах   {mae[i-1]:.2f}".replace(".",",")
        pen.text((center,605),note,"#bbccda",font(19),anchor="mm")
        if i:pen.line((center-240,86,center-240,615),"#283948")
    return im


def film(source,title,reuse=None):
    src=output_folder(source,NAME)
    folder=output_folder(title,NAME)
    out=folder/"experiment.mp4"
    if out.exists():raise FileExistsError(out)
    folder.mkdir(parents=True,exist_ok=True)
    tmp=out.with_suffix(".build.mp4")
    seq=PixelCentre(discover(ASSETS)[NAME])
    report=json.loads((src/"report.json").read_bytes())
    digest=sha(src/"walk.glb")
    if (seq.period!=45 or report["angle"]!=30 or digest!=report["hashes"]["walk.glb"] or
            report["registration"]!=json.loads(json.dumps(seq.manifest()))):
        raise ValueError("Source or camera mismatch")
    stats={}
    clips={}
    params=None
    views=[0,16,*TEST]
    for k,group in enumerate([DEVELOPMENT,TEST]):
        cache=reuse[k] if reuse else None
        data,labels=inputs(src,seq,group,cache)
        params,metrics,shaded=evaluate(seq,data,labels,params)
        if cache:
            path=output_folder(cache,NAME)
            if (path/"light423.json").exists():
                info=json.loads((path/"light423.json").read_bytes())
                if (info["digest"]!=digest or not np.allclose(info["params"],params) or
                        not np.array_equal(np.load(path/"shaded423.npy"),shaded)):
                    raise ValueError("Inconsistent cached evaluation")
        stats["test" if k else "development"]=metrics
        for d in group:
            ids=labels[:,0]==d
            if d in views:
                clips[d]=(data[ids],shaded[ids],metrics[str(d)]["mae"])
    n=len(views)*seq.period*3
    cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1440x640",
         "-r","10","-i","-","-an","-filter_threads","1","-vf","fps=30","-c:v","h264_nvenc",
         "-preset","p4","-tune","hq","-rc","vbr","-cq","15","-b:v","0","-pix_fmt","yuv420p",
         "-movflags","+faststart",str(tmp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE,env=encoder_environment()) as stream:
        for d in views:
            rows,shaded,errors=clips[d]
            for p,(row,glint) in enumerate(zip(rows,shaded,strict=True)):
                pic=panel([row[:,:,4:8],row[:,:,:4],glint],d,p,errors)
                stream.stdin.write(pic.tobytes())
        stream.stdin.close()
        if stream.wait():raise RuntimeError("Encoder failed")
    count=int(subprocess.check_output(["ffprobe","-v","error","-count_frames","-select_streams","v:0",
        "-show_entries","stream=nb_read_frames","-of","csv=p=0",str(tmp)],text=True))
    if count!=n:raise ValueError("Missing frames")
    tmp.replace(out)
    save(folder/"stats.json",dict(source=source,glb=digest,params=params.tolist(),stats=stats,
         views=views,frames=n,fps=30,period=seq.period,sha256=sha(out),applied_to_glb=False))
    print(out,n,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("title")
    parser.add_argument("--reuse",nargs=2,metavar=("DEVELOPMENT","TEST"))
    throttle(1)
    film(**vars(parser.parse_args()))