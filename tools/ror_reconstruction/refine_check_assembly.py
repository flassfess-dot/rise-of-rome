"""Audit the split assembly against the original rig, its motion reports and the rendered comparison."""
import json
import subprocess

import numpy as np

from night_worker import save,sha,throttle
from refine_dense import result
from refine_fit import Skin
from refine_motion import result as motion_result
from refine_review import valid_standing
from refine_source import ROOT,output_folder
from refine_suite import verified
from rig_gltf import read_glb


def read(path):
    return json.loads(path.read_bytes())


def check_hitch(source,meta,assembly,rig,raw,tags):
    import trimesh
    from refine_hitch import rebuild,link_stats
    record=meta["hitch"]
    assert record["version"]==source.parent.name and record["source"]==sha(source/"walk.glb")
    assert "Hitch" in assembly["nodes"] and meta["tile"]["wood"]["Hitch"]>0
    with np.load(source/"standing.npz") as parts,np.load(source/"correction.npz") as ref:
        base=ref["base"]
        faces=np.load(source/"surface.npz")["f"]
        mesh=trimesh.Trimesh(base,faces,process=False)
        old=Skin.load(source/"skin.npz")
        body,skin,points,roles,links=rebuild(mesh,old,ref["points"],parts["roles"],source.name)
        assert np.array_equal(raw["base"],body.vertices) and np.array_equal(tags,roles)
        assert np.array_equal(raw["shape"],ref["shape"]) and np.array_equal(raw["weights"],ref["weights"])
        assert np.max(np.abs(points-raw["points"]))<.001
        assert all(np.array_equal(getattr(rig,key),v) for key,v in vars(skin).items())
        stats=link_stats(body,points,roles,links)
        assert all(record[key]==val for key,val in stats.items())
        assert len(links)==(1 if source.name=="scythed_chariot" else 2)
        gaps=np.array([r["tip_distance_px"] for r in assembly["values"]])
        assert gaps.shape==(46,len(links)) and 0.<gaps.min()<=gaps.max()<1.
        assembly.update(hitch_min_px=float(gaps.min()),hitch_max_px=float(gaps.max()))
        return base


def check_crew(src,previous,meta,assembly,rig,raw,pack):
    """Replay the verified hitch, then the stance, and audit the complete texture delta."""
    import trimesh
    from refine_stance import apply
    from refine_stance_paint import coordinates,limits,audit_texture
    from rig_gltf import read_mesh
    reference=meta["stance"]
    assert src.name in ("chariot","scythed_chariot")
    assert previous.parent.name==reference["version"] and sha(previous/"walk.glb")==reference["source"]
    base=output_folder(meta["hitch"]["version"],src.name)
    old=Skin.load(previous/"skin.npz")
    with np.load(previous/"standing.npz") as parts,np.load(previous/"correction.npz") as ref:
        fitted=check_hitch(base,meta,assembly,old,ref,parts["roles"])
        for key in ["roles","used","index","floor","sole","inside","removed_fixed"]:
            assert np.array_equal(parts[key],pack[key])
        assert all(np.array_equal(getattr(rig,k),value) for k,value in vars(old).items())
        faces=np.load(previous/"surface.npz")["f"]
        model=trimesh.Trimesh(ref["base"],faces,process=False)
        scale=float(ref["scale"])
        body,points,info=apply(previous,model,old,ref["shape"],ref["points"],parts["roles"],
                               parts["sole"],meta["station"],scale)
        assert info==reference
        assert np.array_equal(body.vertices,raw["base"]) and np.array_equal(faces,np.load(src/"surface.npz")["f"])
        assert np.array_equal(points,raw["points"]) and np.array_equal(raw["weights"],ref["weights"])
        assert np.array_equal(ref["shape"],raw["shape"])
        tile=meta["tile"]
        assert tile["stance"]["source"]==reference["source"] and tile["stance"]["rays"]>0
        path=src/"walk.glb"
        painted=read_mesh(path)[-1]
        start=len(painted)-tile["side"]
        grids=coordinates(path,body,pack["roles"],scale,start,tile["side"],high=True)
        before,allowed=limits(path,previous,grids,start)
        audit=audit_texture(painted,before,allowed,grids,start)
        assert all(tile["stance"][key]==val for key,val in audit.items())
        assert read(src/"report.json")["after"]["rgb_mae"]<read(previous/"report.json")["after"]["rgb_mae"]
        return fitted


def check_trace(src,previous,meta,assembly,rig,raw,pack):
    import trimesh
    from refine_trace_mesh import trace_record,reconstruct
    from rig_gltf import read_mesh
    stored=meta["trace"]
    start,record,lines=trace_record(output_folder(stored["measurement"],src.name))
    assert start==previous and all(stored[k]==v for k,v in record.items())
    old=Skin.load(previous/"skin.npz")
    parent=output_folder(meta["hitch"]["version"],src.name)
    with np.load(previous/"standing.npz") as parts,np.load(previous/"correction.npz") as ref:
        base=ref["base"]
        faces=np.load(previous/"surface.npz")["f"]
        labels=parts["roles"]
        fitted=check_hitch(parent,meta,assembly,old,ref,labels)
        mesh=trimesh.Trimesh(base,faces,process=False)
        body,skin,shape,actual,keep=reconstruct(mesh,old,ref["shape"],ref["points"],labels,lines,record["radius"])
        assert stored["vertices"]==len(body.vertices)-len(base)>0 and stored["removed"]==int((~keep).sum())
        assert np.array_equal(body.vertices,raw["base"]) and np.array_equal(body.faces,np.load(src/"surface.npz")["f"])
        assert np.array_equal(shape,raw["shape"]) and np.array_equal(ref["weights"],raw["weights"])
        assert np.max(abs(actual-raw["points"]))<.001
        assert np.array_equal(ref["points"],raw["points"][:,:len(base)])
        assert np.array_equal(parts["index"][keep[:len(parts["index"])]],pack["index"])
        for key in ["roles","used","floor","sole","inside"]:
            assert np.array_equal(parts[key],pack[key][:len(base)])
        assert np.all(pack["roles"][len(base):]=="Driver")
        assert all(np.array_equal(getattr(rig,key),v) for key,v in vars(skin).items())
        tex=read_mesh(previous/"walk.glb")[-1]
        after=read_mesh(src/"walk.glb")[-1]
        assert np.array_equal(after[:len(tex),:len(tex)],tex)
        assert len(after)-len(tex)==meta["tile"]["trace_side"]==128
        assert np.all(after[len(tex):,len(tex):]==record["colour"])
        return fitted


def check_finish(src,previous,meta,assembly,rig,raw,pack):
    """Rebuild the four new timbers and verify every earlier piece and moment of the animation."""
    import trimesh
    from refine_panels import build
    from refine_coach_paint import field_map
    from rig_gltf import read_mesh,accessor
    stat=meta["finish"]
    if "joinery" in stat:
        assert "stance" in stat
        before_fit=previous
        assert before_fit.parent.name==stat["joinery"]["version"]
        assert verified(before_fit) and sha(before_fit/"walk.glb")==stat["joinery"]["source"]
        previous=output_folder(stat["version"],src.name)
        assert previous!=before_fit and verified(previous)
    if "stance" in stat:
        assert "local" in stat
        reference=output_folder(stat["stance"]["version"],src.name)
        assert reference!=src and verified(reference) and sha(reference/"walk.glb")==stat["stance"]["source"]
    assert stat["version"]==previous.parent.name and stat["source"]==sha(previous/"walk.glb")
    old=Skin.load(previous/"skin.npz")
    traced=output_folder(meta["trace"]["version"],src.name)
    with np.load(previous/"standing.npz") as parts,np.load(previous/"correction.npz") as ref:
        fitted=check_trace(previous,traced,meta,assembly,old,ref,parts)
        base=ref["base"]
        faces=np.load(previous/"surface.npz")["f"]
        model=trimesh.Trimesh(base,faces,process=False)
        body,skin,shape,actual,tags=build(model,old,ref["shape"],ref["points"],parts["roles"])
        original_change=np.flatnonzero(np.any(body.vertices[:len(base)]!=base,axis=1))
        if "local" in stat:
            from refine_cart_local import verify_local,read_scores
            from refine_cart_fit import fitted_body
            report=stat["local"]
            folder=output_folder(report["version"],src.name)
            selected,offset,first=verify_local(folder,body,actual,tags)
            fit=read(folder/"fit.json")
            assert all(report[k]==fit[k] for k in ("source","hash","evidence","before","after"))
            assert report["vertices"]==len(selected) and 0<report["offset_px"]<12.
            body=fitted_body(body,tags,selected,body.vertices[selected],offset)
            actual[:,selected]+=offset
            scores=read_scores(before_fit if "joinery" in stat else src)
            initial=read_scores(first)
            assert np.min(scores-read_scores(previous))>0.
            assert np.min((scores-initial).mean(1))>0. and scores.min()>initial.min()
            with np.load(folder/"fit.npz") as fit_values:
                predicted=read_scores(reference) if "stance" in stat else scores
                assert np.max(abs(fit_values["estimated"]-predicted))<.001
        if "stance" in stat:
            from refine_stance import apply
            before_stance=body
            body,actual,replay=apply(reference,body,skin,shape,actual,tags,pack["sole"],meta["station"],float(ref["scale"]))
            assert replay==stat["stance"]
            leg=np.any(body.vertices!=before_stance.vertices,axis=1)
            assert np.all(tags[leg]=="Driver") and np.all(leg[pack["sole"]])
            assert not np.array_equal(before_stance.vertices[pack["sole"]],raw["base"][pack["sole"]])
            assert np.array_equal(before_stance.vertices[pack["sole"],2],raw["base"][pack["sole"],2])
            assert scores.mean()>predicted.mean() and scores.min()>=predicted.min()
            standing=before_fit if "joinery" in stat else src
            assert read(standing/"report.json")["after"]["rgb_mae"]<read(reference/"report.json")["after"]["rgb_mae"]
        if "joinery" in stat:
            from refine_joinery import apply as join
            body,actual,replay=join(before_fit,body,skin,shape,actual,tags)
            assert replay==stat["joinery"] and replay["caps"]==meta["hitch"]["caps"]
            assert set(replay["changed"])=={"Frame","Body","Rail","Hitch","Trim"}
            assert all(replay["changed"].values())
            assert np.array_equal(read_mesh(before_fit/"walk.glb")[-1],read_mesh(src/"walk.glb")[-1])
            after=read_scores(src)
            assert after.mean()>scores.mean() and after.min()>scores.min()
            assert np.min(after-read_scores(previous))>0.
        assert np.array_equal(body.vertices,raw["base"]) and np.array_equal(body.faces,np.load(src/"surface.npz")["f"])
        assert body.body_count==model.body_count+stat["beams"] and stat["beams"]==4
        assert np.array_equal(pack["roles"],tags) and np.array_equal(pack["index"],parts["index"])
        for key in ["used","floor","sole","inside"]:
            assert np.array_equal(parts[key],pack[key][:len(base)])
        assert np.array_equal(shape,raw["shape"]) and np.array_equal(ref["weights"],raw["weights"])
        assert np.array_equal(actual,raw["points"])
        assert all(np.array_equal(getattr(rig,key),v) for key,v in vars(skin).items())
        changed=np.flatnonzero(np.any(body.vertices[:len(base)]!=base,axis=1))
        assert set(tags[original_change])=={"Body","Rail","Trim"} and len(original_change)==stat["changed"]
        rigid_change=np.setdiff1d(changed,np.flatnonzero(leg)) if "stance" in stat else changed
        allowed={"Body","Rail","Trim","Frame","Upright"}
        if "joinery" in stat:allowed.add("Hitch")
        assert set(tags[rigid_change])<=allowed
        assert stat["added_faces"]==len(body.faces)-len(faces)>0 and stat["vertices"]==len(tags)-len(base)>0
        assert np.all(tags[len(base):]=="Frame")
        keep=np.setdiff1d(np.arange(len(base)),changed)
        if "local" in stat:keep=np.setdiff1d(keep,selected)
        assert np.array_equal(raw["points"][:,keep],ref["points"][:,keep])
        t=meta["tile"]["finish"]
        assert t["views"]==32 and t["phases"]==45 and t["rays"]>0 and t["texels"]>0
        path=src/"walk.glb"
        before=read_mesh(previous/"walk.glb")[-1]
        tex,mask,use,*rest=field_map(path,body,tags,skin,float(ref["scale"]))
        assert len(tex)-len(before)==t["side"]==256
        protect=(mask&~use)[:len(before),:len(before)]
        if "stance" in stat:
            from refine_stance_paint import coordinates,limits,audit_texture
            side=meta["tile"]["side"]
            start=len(before)-side-meta["tile"]["trace_side"]
            grids=coordinates(path,body,tags,float(ref["scale"]),start,side)
            painted,allowed=limits(path,reference,grids,start)
            assert audit_texture(tex,painted,allowed,grids,start)==t["stance"]
            assert np.array_equal(painted[:len(before),:len(before)][protect],before[protect])
            protect&=~allowed[:len(before),:len(before)]
        assert protect.any() and np.array_equal(tex[:len(before),:len(before)][protect],before[protect])
        assert np.array_equal(before[-128:,-128:],tex[len(before)-128:len(before),len(before)-128:len(before)])
        tree,data=read_glb(path)
        key=tree["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_1"]
        secondary=accessor(tree,data,key)
        assert t["second_uv"]==int((secondary[:,1]<.5).sum())>0
        assert np.max(np.abs(secondary-rest[-1]))<1.e-6
        return fitted


def check_overhang(src,previous,meta,assembly,rig,raw,pack):
    """Replay the standing crew first, then verify the floor and timber contacts."""
    import trimesh
    from scipy.spatial import cKDTree
    from refine_overhang import apply,START
    from rig_gltf import read_mesh
    stat=meta["overhang"]
    assert src.name in ("chariot","scythed_chariot") and previous.parent.name==stat["version"]
    assert sha(previous/"walk.glb")==stat["source"]
    parent=read(previous/"corrective.json")["standing"]
    initial=output_folder(parent["stance"]["version"],src.name)
    assert verified(initial)
    for field in ("stance","hitch","fit","station","driver","driver_faces","rigid_structure","tile"):
        assert parent[field]==meta[field]
    old=Skin.load(previous/"skin.npz")
    with np.load(previous/"standing.npz") as parts,np.load(previous/"correction.npz") as ref:
        fitted=check_crew(previous,initial,parent,assembly,old,ref,parts)
        faces=np.load(previous/"surface.npz")["f"]
        model=trimesh.Trimesh(ref["base"],faces,process=False)
        body,actual,info=apply(previous,model,old,ref["shape"],ref["points"],parts["roles"],parts["sole"])
        assert info==stat and np.array_equal(body.vertices,raw["base"])
        assert np.array_equal(body.faces,np.load(src/"surface.npz")["f"])
        assert np.array_equal(actual,raw["points"])
        assert all(np.array_equal(ref[key],raw[key]) for key in ("shape","weights","scale"))
        assert set(parts.files)==set(pack.files) and all(np.array_equal(parts[k],pack[k]) for k in parts.files)
        assert all(np.array_equal(getattr(rig,k),value) for k,value in vars(old).items())
        changed=np.isin(pack["roles"],["Deck","Frame"])&(ref["base"][:,1]>START)
        assert np.array_equal(ref["base"][~changed],raw["base"][~changed])
        assert np.array_equal(ref["points"][:,~changed],actual[:,~changed])
        gaps=np.asarray([r["beam_distance_px"] for r in assembly["values"]])
        assert gaps.shape==(46,4) and np.max(np.abs(gaps-.15))<.002
        assembly.update(beam_min_px=float(gaps.min()),beam_max_px=float(gaps.max()))
        scale=float(ref["scale"])
        xyz,_,oldf,uv0,tex0=read_mesh(previous/"walk.glb")
        xyz1,_,newf,uv1,tex1=read_mesh(src/"walk.glb")
        assert np.array_equal(uv0,uv1) and np.array_equal(oldf,newf) and np.array_equal(tex0,tex1)
        err,weld=cKDTree(model.vertices).query(xyz/scale)
        assert err.max()<.0004 and np.max(np.linalg.norm(xyz1/scale-body.vertices[weld],axis=1))<.0004
        return fitted


def check_posts(src,previous,meta,assembly,rig,raw,pack,crest=False):
    """Check all four seats and replay the fitted cart from its verified parent."""
    import trimesh
    from scipy.spatial import cKDTree
    from refine_coach_paint import field_map
    from rig_gltf import read_mesh,accessor
    if crest:
        from refine_crest import apply
        step,base="crest","posts"
    else:
        from refine_posts import apply
        step,base="posts","braces"
    stat=meta[step]
    assert src.name=="chariot_archer" and previous.parent.name==stat["version"]
    assert sha(previous/"walk.glb")==stat["source"]
    parent=read(previous/"corrective.json")["standing"]
    initial=output_folder(parent[base]["version"],src.name)
    assert verified(initial)
    for field in ("braces","finish","hitch","trace","fit","station","driver","driver_faces","rigid_structure","tile"):
        assert parent[field]==meta[field]
    if crest:assert parent["posts"]==meta["posts"]
    old=Skin.load(previous/"skin.npz")
    with np.load(previous/"standing.npz") as parts,np.load(previous/"correction.npz") as ref:
        replay=check_posts if crest else check_braces
        fitted=replay(previous,initial,parent,assembly,old,ref,parts)
        faces=np.load(previous/"surface.npz")["f"]
        model=trimesh.Trimesh(ref["base"],faces,process=False)
        body,actual,info=apply(previous,model,old,ref["shape"],ref["points"],parts["roles"])
        assert info==stat and np.array_equal(body.vertices,raw["base"])
        assert np.array_equal(body.faces,np.load(src/"surface.npz")["f"])
        assert np.array_equal(actual,raw["points"])
        assert all(np.array_equal(ref[key],raw[key]) for key in ("shape","weights","scale"))
        assert set(parts.files)==set(pack.files) and all(np.array_equal(parts[k],pack[k]) for k in parts.files)
        assert all(np.array_equal(getattr(rig,k),value) for k,value in vars(old).items())
        changed=np.isin(pack["roles"],["Body" if crest else "Upright","Trim"])
        if crest:
            from refine_posts import layout
            for _,_,_,trims,n in layout(ref["base"],parts["roles"]):
                for trim in trims:
                    changed[trim[:n]]=False
                    changed[trim[-2]]=False
            wall=np.where(parts["roles"]=="Body")[0].reshape(71,16)
            changed[wall[:,:4]]=False
            changed[wall[:,12:]]=False
            assert np.array_equal(ref["base"][~changed],raw["base"][~changed])
        assert np.array_equal(ref["points"][:,~changed],actual[:,~changed])
        gaps=np.asarray([r["post_distance_px"] for r in assembly["values"]])
        assert gaps.shape==(46,12) and 0.<gaps.min()<=gaps.max()<1.
        assembly.update(post_min_px=float(gaps.min()),post_max_px=float(gaps.max()))
        scale=float(ref["scale"])
        xyz,_,oldf,uv0,tex0=read_mesh(previous/"walk.glb")
        xyz1,_,newf,uv1,tex1=read_mesh(src/"walk.glb")
        assert np.array_equal(uv0,uv1) and np.array_equal(oldf,newf) and np.array_equal(tex0,tex1)
        err,weld=cKDTree(model.vertices).query(xyz/scale)
        assert err.max()<.0004 and np.max(np.linalg.norm(xyz1/scale-body.vertices[weld],axis=1))<.0004
        tree,data=read_glb(src/"walk.glb")
        key=tree["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_1"]
        secondary=accessor(tree,data,key)
        assert np.max(abs(secondary-field_map(src/"walk.glb",body,pack["roles"],rig,scale)[-1]))<1.e-6
        return fitted


def check_braces(src,previous,meta,assembly,rig,raw,pack):
    """Check that the only new motion belongs to two stays between the horse and handrail."""
    import trimesh
    from scipy.spatial import cKDTree
    from refine_coach_paint import field_map
    from refine_opening_uv import align
    from refine_stays import apply
    from rig_gltf import read_mesh,accessor
    stat=meta["braces"]
    assert src.name=="chariot_archer" and "Front stays" in assembly["nodes"]
    assert previous.parent.name==stat["version"] and sha(previous/"walk.glb")==stat["source"]
    parent=read(previous/"corrective.json")["standing"]
    for field in ("finish","hitch","trace","fit","station","driver","driver_faces","rigid_structure"):
        assert parent[field]==meta[field]
    initial=output_folder(parent["finish"]["joinery"]["version"],src.name)
    old=Skin.load(previous/"skin.npz")
    with np.load(previous/"standing.npz") as parts,np.load(previous/"correction.npz") as ref:
        fitted=check_finish(previous,initial,parent,assembly,old,ref,parts)
        faces=np.load(previous/"surface.npz")["f"]
        model=trimesh.Trimesh(ref["base"],faces,process=False)
        body,skin,shape,actual,tags,info=apply(previous,model,old,ref["shape"],ref["points"],parts["roles"])
        assert info==stat and np.array_equal(body.vertices,raw["base"])
        assert np.array_equal(body.faces,np.load(src/"surface.npz")["f"])
        assert np.array_equal(shape,raw["shape"]) and np.array_equal(ref["weights"],raw["weights"])
        assert np.array_equal(actual,raw["points"]) and np.array_equal(tags,pack["roles"])
        assert all(np.array_equal(getattr(rig,k),value) for k,value in vars(skin).items())
        n=len(model.vertices)
        for key in ("used","floor","sole","inside"):
            assert np.array_equal(pack[key][:n],parts[key])
        assert all(not np.any(pack[key][n:]) for key in ("floor","sole","inside"))
        assert np.array_equal(parts["index"],pack["index"]) and np.all(tags[n:]=="Brace")
        assert np.array_equal(pack["used"][n:],parts["used"][-1]+1+np.arange(info["vertices"]))
        gaps=np.asarray([r["stay_distance_px"] for r in assembly["values"]])
        assert gaps.shape==(46,4) and 0.<gaps.min()<=gaps.max()<1.
        assembly.update(stay_min_px=float(gaps.min()),stay_max_px=float(gaps.max()))
        scale=float(ref["scale"])
        xyz,_,oldf,uv0,tex0=read_mesh(previous/"walk.glb")
        xyz1,_,newf,uv1,tex1=read_mesh(src/"walk.glb")
        tile=meta["tile"]["braces"]
        assert tile["views"]==32 and tile["phases"]==45 and tile["rays"]>=1000 and tile["texels"]>=600
        assert {k:v for k,v in meta["tile"].items() if k!="braces"}==parent["tile"]
        assert len(tex1)-len(tex0)==tile["side"]==128
        assert np.array_equal(tex0,tex1[:len(tex0),:len(tex0)])
        err,weld=cKDTree(model.vertices).query(xyz/scale)
        err1,weld1=cKDTree(body.vertices).query(xyz1/scale)
        assert err.max()<.0004 and err1.max()<.0004 and np.array_equal(weld1[newf],body.faces)
        prior=align(model.faces,oldf,weld)
        assert np.max(abs(uv0[prior]*(len(tex0)-1)-uv1[newf[:len(faces)]]*(len(tex1)-1)))<.001
        assert np.min(uv1[weld1>=n]*(len(tex1)-1))>=len(tex0)+4.
        tree,data=read_glb(src/"walk.glb")
        key=tree["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_1"]
        secondary=accessor(tree,data,key)
        assert np.max(abs(secondary-field_map(src/"walk.glb",body,tags,skin,scale)[-1]))<1.e-6
        return fitted


def check_pbr(scene,data):
    from io import BytesIO
    from PIL import Image
    from refine_material import material_map
    from rig_gltf import accessor
    mat,=scene["materials"]
    settings=mat["pbrMetallicRoughness"]
    slot=settings["metallicRoughnessTexture"]
    assert slot["texCoord"]==1 and settings["metallicFactor"]==1.
    assert abs(settings["roughnessFactor"]*230/255.-.9)<1.e-6
    image=scene["images"][scene["textures"][slot["index"]]["source"]]
    buf=scene["bufferViews"][image["bufferView"]]
    start=buf.get("byteOffset",0)
    with Image.open(BytesIO(data[start:start+buf["byteLength"]])) as tex:
        assert np.array_equal(np.asarray(tex),material_map(estimated=True,rim_finish=True))
    for obj in scene["meshes"]:
        p,=obj["primitives"]
        uv=accessor(scene,data,p["attributes"]["TEXCOORD_1"])
        assert np.all(uv[:,1]==(.25 if obj["name"] in ("Wheel.L rim","Wheel.R rim") else .75))


def check(name,version,output,compare=None):
    if not __debug__:raise RuntimeError("Run with checks enabled")
    root=ROOT/"experiments"
    src=output_folder(version,name)
    dest=output_folder(output,name)
    record=read(src/"report.json")
    geo=read(src/"geometry.json")
    digest=sha(src/"walk.glb")
    assert verified(src),name
    data=dict(name=name,glb=digest,topology=record["topology"],samples=record["samples"],
              corrective=read(src/"corrective.json"),bones=geo["bones"])
    assert valid_standing(data),name
    meta=data["corrective"]["standing"]
    previous=output_folder(compare or ("standing_v575" if name=="chariot_archer" else "family_v327"),name)
    old=read(previous/"report.json")
    assert verified(previous)
    assert record["registration"]==old["registration"] and record["previous_hash"]==old["previous_hash"]
    assert record["checks"]==[0,0] and record["max_pairs"]==0 and record["loop_error"]<1.e-5
    assert data["topology"]["rest_crossing_pairs"]==0
    motion=motion_result(root,digest,45)
    assert motion["hits"]==0 and not motion["partial"] and motion["samples"]==5760
    dense=result(root,digest,geo["crossing_pairs"],geo["topology"]["rest_crossing_pairs"])
    assert dense and dense["substeps"]==16 and dense["samples"]==720 and dense["total"]==dense["peak"]==dense["rest"]==0
    proof=read(dest/"parts.json")
    split=sha(dest/"assembly.glb")
    assert proof["source"]==digest and proof["output"]==split
    ver=read(dest/"validation.json")
    assert ver["issues"]["numErrors"]==ver["issues"]["numWarnings"]==0
    assembly=read(dest/"assembly.json")
    assert len(assembly["values"])==46 and set(r["phase"] for r in assembly["values"])==set(range(46))
    assert not any(r["crossings"] or r["floor_distance_mm"]>2.02 for r in assembly["values"])
    assert assembly["minimum"]>40 and assembly["max_error"]<.008
    assert 1.94<assembly["low"]<=assembly["high"]<2.02
    assert assembly["floor"]==meta["floor"] and assembly["sole"]==40 and assembly["joints"]==geo["bones"]
    scene,raw_scene=read_glb(dest/"assembly.glb")
    parts=proof["parts"]
    assert len(scene["meshes"])==len(parts) and len(scene["animations"])==len(scene["skins"])==1
    assert len(scene["images"])==1+int("finish" in meta)
    if "finish" in meta:check_pbr(scene,raw_scene)
    assert set(assembly["nodes"])==set(t["name"] for t in scene["meshes"])==set(t["name"] for t in parts)
    assert {"Wooden floor","Wooden frame","Driver","Painted box","Wheel.R rim","Wheel.L rim"}<=set(assembly["nodes"])
    assert sum(1 for c in scene["animations"][0]["channels"] if c["target"]["path"]=="weights")==len(parts)
    assert sum(r["faces"] for r in parts)==record["topology"]["faces"]
    assert parts[1]["faces"]==meta["driver_faces"]
    with np.load(src/"standing.npz") as pack, np.load(src/"correction.npz") as raw, np.load(dest/"groups.npz") as remap:
        tags,used=pack["roles"],pack["used"]
        driver=tags=="Driver"
        assert np.array_equal(driver,pack["inside"]) and np.array_equal(driver,remap["group"]==1)
        rigid=np.isin(tags,["Deck","Frame","Rail","Body","Upright","Trim"])
        rig=Skin.load(src/"skin.npz")
        assert rig.names[meta["station"]]=="Detail.Frame"
        assert (rig.ids[rigid,0]==meta["station"]).all() and (rig.weights[rigid,0]==1).all()
        assert not raw["shape"][:,rigid].any()
        assert np.max(np.abs(raw["points"][:,rigid]-raw["base"][rigid]))<.001
        if "fit" in meta:
            from refine_cart_views import FIXTURES
            fit=meta["fit"]
            fit_dir=output_folder(fit["version"],name)
            stats=read(fit_dir/"fit.json")
            assert all(fit[key]==stats[key] for key in ("source","hash","evidence","before","after"))
            original=output_folder(stats.get("reference_version","coach_v627"),name)
            assert verified(original) and stats["hash"]==sha(fit_dir/"fit.npz") and stats["source"]==sha(original/"walk.glb")
            if "overhang" in meta:
                calibrated=check_overhang(src,previous,meta,assembly,rig,raw,pack)
            elif "posts" in meta:
                calibrated=check_posts(src,previous,meta,assembly,rig,raw,pack,crest="crest" in meta)
            elif "braces" in meta:
                calibrated=check_braces(src,previous,meta,assembly,rig,raw,pack)
            elif "finish" in meta:
                calibrated=check_finish(src,previous,meta,assembly,rig,raw,pack)
            elif "stance" in meta:
                calibrated=check_crew(src,previous,meta,assembly,rig,raw,pack)
            elif "trace" in meta:
                calibrated=check_trace(src,previous,meta,assembly,rig,raw,pack)
            elif "hitch" in meta:
                calibrated=check_hitch(previous,meta,assembly,rig,raw,tags)
            else:
                assert original==previous and "Hitch" not in tags
                calibrated=raw["base"]
            assert fit["before"]<fit["after"] and old["after"]["mean"]<record["after"]["mean"]
            assert 0<fit["offset_px"]<18 and meta["tile"]["measured_texels"]>0
            with np.load(fit_dir/"fit.npz") as fitted,np.load(original/"correction.npz") as ref:
                selected=fitted["vertex"]
                assert np.array_equal(selected,np.flatnonzero(np.isin(tags[:len(calibrated)],FIXTURES+("Hitch",))))
                assert len(selected)==fit["vertices"] and np.array_equal(np.where(tags=="Hitch","Frame",tags)[selected],fitted["labels"])
                assert np.array_equal(fitted["reference"],ref["base"][selected])
                assert np.array_equal(fitted["reference"]+fitted["delta"],calibrated[selected])
                keep=np.isin(tags,["Deck","Wheel.R","Wheel.L"])
                if "overhang" in meta:
                    from refine_overhang import START
                    deck=np.flatnonzero(tags=="Deck")
                    with np.load(previous/"correction.npz") as parent:
                        assert np.array_equal(ref["base"][deck],parent["base"][deck])
                        assert np.max(np.abs(ref["points"][:,deck]-parent["points"][:,deck]))<.001
                        keep[deck]=parent["base"][deck,1]<=START
                stance=meta.get("stance",meta.get("finish",{}).get("stance"))
                if stance:
                    old_pose=output_folder(stance["version"],name)
                    feet=np.flatnonzero(pack["sole"])
                    with np.load(old_pose/"correction.npz") as original_pose:
                        assert np.array_equal(ref["base"][feet],original_pose["base"][feet])
                        assert np.max(np.abs(original_pose["points"][:,feet]-ref["points"][:,feet]))<.001
                        assert np.max(np.abs(raw["points"][:,feet,2]-ref["points"][:,feet,2]))<.001
                else:keep|=pack["sole"]
                keep=np.flatnonzero(keep)
                assert np.array_equal(ref["base"][keep],raw["base"][keep])
                assert np.max(np.abs(raw["points"][:,keep]-ref["points"][:,keep]))<.001
        if name=="chariot_archer":
            x,y,z=raw["base"].T
            left=driver&(x< -85.)&(z>156.)
            right=driver&(x>75.)&(y<-36.)&(z<120.)
            counts=[int((side&(used<meta["original_vertices"])).sum()) for side in [left,right]]
            assert min(counts)>0,counts
            assert np.all(raw["points"][:,left,0].min(1)<-84.) and np.all(raw["points"][:,right,0].max(1)>74.)
        else:counts=None
    film=read(dest/"compare.json")
    assert film["sha256"]==sha(dest/"compare.mp4")
    assert film["sources"]==[sha(previous/"walk.glb"),digest,split]
    stats=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-show_entries",
        "stream=width,height,codec_name,duration,avg_frame_rate,nb_frames","-of","json",str(dest/"compare.mp4")]))["streams"][0]
    assert float(stats["duration"])==24. and stats["width"]==1440 and stats["height"]==870
    assert stats["codec_name"]=="h264" and stats["avg_frame_rate"]=="30/1" and int(stats["nb_frames"])==film["frames"]==720
    assert film["views"]==[0,16,24,8,4,20,12,28] and all((dest/f"D{d:02}.png").stat().st_size>10000 for d in film["views"])
    scores=np.asarray(read(src/"scores.json")["values"])[:,:,1,0]
    assert scores.shape==(32,45) and abs(scores.mean()-record["after"]["mean"])<1.e-6
    fields=["assembly.glb","assembly.json","compare.mp4","compare.json","validation.json","parts.json","groups.npz"]
    report=dict(name=name,source=version,files={key:sha(dest/key) for key in fields},dense=dense,motion=motion,
        previous=old["after"],current=record["after"],structure=meta,parts=proof,driver_end_vertices=counts,
        dimensions=stats,views=film["views"],assembly={k:v for k,v in assembly.items() if k!="values"})
    save(dest/"verified.json",report)
    print(name,len(parts),counts,"mean",old["after"]["mean"],"->",scores.mean(),
          "min",scores.min(),"RGB",record["after"]["rgb_mae"],flush=True)
    return report


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("version")
    parser.add_argument("output")
    parser.add_argument("units",nargs="+")
    parser.add_argument("--compare",help="Earlier checked rig in the centre of the video")
    args=parser.parse_args()
    throttle(1)
    for name in args.units:check(name,args.version,args.output,args.compare)