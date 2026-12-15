"""Regression checks for narrow features, bind-pose repairs and matched-camera scores."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import torch
import trimesh

from refine_bind import cases,result
from refine_carried import cap_indices
from refine_contours import Silhouettes
from refine_grip import rebind
from refine_guide import residue,support
from refine_profile import fit
from refine_review import regressions
from refine_subframe import subposes
from refine_tune import focus_gain
from test_refine import toy_skin


class DetailTests(unittest.TestCase):
    def test_dense_continuations_keep_wheel_and_basket_constraints(self):
        from unittest.mock import patch
        from refine_suite import worker_command
        with TemporaryDirectory() as tmp,patch("refine_suite.ROOT",Path(tmp)):
            name="villager_farmer_carry"
            parent=Path(tmp)/"experiments"/"prior"/name
            parent.mkdir(parents=True)
            with self.assertRaises(ValueError):worker_command(Path("."),"run",name,100,dense=True)
            with self.assertRaises(ValueError):worker_command(Path("."),"run",name,100,"prior",True,True,True)
            def command(unit):
                return worker_command(Path("."),"run",unit,100,"prior",dense=True)
            plain=command(name)
            self.assertIn("--ease",plain)
            self.assertIn("--rest",plain)
            self.assertIn("--settle",plain)
            (parent/"basket.json").write_text("{}")
            basket=command(name)
            self.assertEqual(basket[basket.index("--steps")+1],"0")
            self.assertNotIn("--ease",basket)
            self.assertNotIn("--settle",basket)
            cart=command("chariot")
            self.assertEqual(cart[cart.index("--rim-steps")+1],"0")
            self.assertTrue(any("refine_carriage.py" in x for x in cart))
            for args in (cart,plain,basket):
                self.assertEqual(args[args.index("--substeps")+1],"16")
                self.assertIn("--all-phases",args)

    def test_adaptive_continuation_respects_the_joint_budget_and_protected_parts(self):
        from unittest.mock import patch
        from refine_suite import worker_command
        name="villager_fisher_carry"
        with TemporaryDirectory() as tmp,patch("refine_suite.ROOT",Path(tmp)):
            parent=Path(tmp)/"experiments"/"prior"/name
            parent.mkdir(parents=True)
            (parent/"geometry.json").write_text(json.dumps(dict(bones=232)))
            def command():
                return worker_command(Path("."),"pass",name,315,"prior",True,True)
            args=command()
            for flag in ["--balance","--folds","--debris","--mend","--settle"]:self.assertIn(flag,args)
            self.assertEqual(args[args.index("--controls")+1],"20")
            (parent/"geometry.json").write_text(json.dumps(dict(bones=252)))
            self.assertNotIn("--controls",command())
            (parent/"feature.json").write_text("{}")
            with self.assertRaises(ValueError):command()
            with self.assertRaises(ValueError):worker_command(Path("."),"pass","chariot",315,"prior",True,True)
            with self.assertRaises(ValueError):worker_command(Path("."),"pass",name,0,"prior",True,True)


    def test_video_uses_the_accepted_variants_and_actual_worst_views(self):
        from refine_highlights import selection
        a=dict(name="a",version="v1",after=dict(worst=.91))
        b=dict(name="b",version="v2",after=dict(worst=.78))
        snap=dict(variants={"b":[b],"a":[dict(a,version="v3",regressions=["x"]),a]})
        self.assertEqual(selection(snap),["v1/a","v2/b"])
        self.assertEqual(selection(snap,1),["v2/b"])
        with self.assertRaises(ValueError):selection(dict(snap,pending=["c"]))
        with self.assertRaises(ValueError):selection(snap,3)


    def test_equal_rigs_prefer_fewer_joints(self):
        row=dict(reference="same",samples=2,peak_pairs=0,hits=0,total_pairs=0,loop=0.,bones=120,
                 topology=dict(boundary_edges=0,edges_over_two_faces=0,**{"rest_area_under_1e-12_m2":0}),
                 after=dict(mean=.97,worst=.94,bottom=.95,rgb_mae=17.))
        extra=dict(row,bones=180,controls=True)
        self.assertTrue(regressions(row,extra))
        self.assertFalse(regressions(row,dict(extra,after=dict(row["after"],mean=.98))))
        self.assertFalse(regressions(row,dict(extra,after=dict(row["after"],rgb_mae=16.))))


    def test_patch_preserves_boundary_and_uses_an_alternate_diagonal(self):
        from refine_seal import boundary,minimal_disk
        v=np.array([[0.,0.,0.],[1,0,0],[1,1,0],[0,1,0]])
        f=np.array([[0,1,2],[0,2,3]])
        loop,chi=boundary(f)
        self.assertEqual(chi,1)
        self.assertEqual(set(loop),set(range(4)))
        new=minimal_disk(v,loop,{(0,2)})
        self.assertEqual(len(new),2)
        self.assertEqual(set(new[0])&set(new[1]),{1,3})
        self.assertTrue((np.cross(v[new[:,1]]-v[new[:,0]],v[new[:,2]]-v[new[:,0]])[:,2]>0).all())
        self.assertIsNone(minimal_disk(v,loop,{(0,2)},forbidden={(0,1,3)}))
        self.assertIsNone(boundary(np.vstack([f,f+4])))

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA required")
    def test_patch_report_counts_the_full_orbit_and_internal_background(self):
        from refine_seal import compare_masks
        m=trimesh.creation.box(extents=[6.,6.,2.])
        small=trimesh.creation.box(extents=[2.,2.,2.])
        rig=SimpleNamespace(points=lambda v: v[None])
        orbit=SimpleNamespace(canvas_size=16,anchor=(8.,8.),basis=lambda d,a:np.eye(3))
        masks=np.zeros((32,16,16),np.uint8)
        masks[:,4:13,4:13]=255
        masks[:,6,6]=0
        seq=SimpleNamespace(orbit=orbit,period=1,masks=lambda phase:masks)
        report=compare_masks(seq,30,(small,rig),(m,rig))
        self.assertEqual(report["frames"],32)
        self.assertEqual(report["counts"]["filled_openings"],32)
        self.assertEqual(report["counts"]["foreground_lost"],0)
        self.assertGreater(report["counts"]["foreground_added"],0)

    def test_require_both_visible_evidence_and_intersections_for_debris(self):
        from refine_islands import debris
        record=dict(vertices=10,diameter=3.,supported=1,background=5,visible=14,crossings=8,supported_views=1)
        self.assertTrue(debris(record,960))
        for extra in [dict(vertices=50),dict(visible=900),dict(supported=35),dict(crossings=0),dict(diameter=30)]:
            self.assertFalse(debris(dict(record,**extra),960))
        long=dict(record,diameter=15.,supported=3,background=86,visible=90)
        self.assertTrue(debris(long,960))
        self.assertFalse(debris(dict(long,background=12),960))
        self.assertFalse(debris(dict(long,visible=1540),960))

    def test_split_joint_keeps_keys_and_subframes_without_extra_influences(self):
        from refine_controls import refine_controls
        skin=toy_skin()
        skin.names[1]="Surface.001"
        skin.ids=np.tile([1,0,0,0],(32,1))
        skin.weights=np.tile([.85,.15,0.,0.],(32,1))
        v=np.column_stack([np.arange(32.),np.ones(32),np.zeros(32)])
        force=np.zeros((2,32,3))
        force[:,:16,0]=-1.
        force[:,16:,0]=1.
        rig,info=refine_controls(v,skin,force,1)
        self.assertEqual(len(info),1)
        self.assertEqual(info[0]["vertices"],16)
        np.testing.assert_array_equal(rig.weights,skin.weights)
        self.assertEqual(rig.parents,[-1,0,1])
        def xyz(s):
            rot,pos=subposes(s)
            return replace(s,world=rot,pos=pos).points(v)
        np.testing.assert_allclose(xyz(skin),xyz(rig),atol=1.e-7)
        with self.assertRaises(ValueError):refine_controls(v,skin,force,255)
        with self.assertRaises(ValueError):refine_controls(v,skin,force*0.,1)
        skin.names[-1]="Shin.L"
        with self.assertRaises(ValueError):refine_controls(v,skin,force,1)

    def test_caps_ignore_uv_duplicates_after_rotation(self):
        arc=np.arange(12)*np.pi/6
        ring=np.column_stack([np.cos(arc),np.sin(arc),np.zeros(12)])*.02
        centers=np.array([[0,0,-.8],[0,0,.8]])
        xyz=np.vstack([ring+centers[0],ring,ring+centers[1],centers])
        xyz=np.vstack((xyz,xyz[[0,24,0,1]]))
        r=Rotation.from_rotvec([.02,.52,-1.02]).as_matrix()
        points=xyz@r+[4,3,7]
        a,b=cap_indices(points,1.6)
        self.assertEqual((len(a),len(b)),(13,13))
        self.assertEqual({round(xyz[id[0],2],4) for id in (a,b)},{-.8,.8})
        with self.assertRaises(ValueError):cap_indices(points,1.1)

    def test_nearby_skin_follows_guide_with_four_weights(self):
        skin=toy_skin()
        skin.names[-1]="Detail.01"
        skin.ids[-2:]=[1,0,0,0]
        skin.weights[-2:]=[1.,0,0,0]
        m=SimpleNamespace(vertices=np.array([[0.,.9,0.],[0,12,0],[-8,0,0],[8,0,0]]))
        old=skin.points(m.vertices)
        new=support(m,skin)
        self.assertEqual(new.names[-1],"Detail.Support")
        np.testing.assert_array_equal(new.world[:,-1],skin.world[:,-1])
        np.testing.assert_array_equal(new.points(m.vertices)[:,1:],old[:,1:])
        np.testing.assert_array_equal(new.ids[1:],skin.ids[1:])
        np.testing.assert_allclose(new.weights.sum(1),1)
        self.assertEqual(new.weights.shape,(4,4))
        self.assertEqual(new.ids[0,0],2)
        self.assertEqual(new.weights[0,0],1.)
        with self.assertRaises(ValueError):support(m,new)
        with self.assertRaises(ValueError):support(m,skin,width=0)

    def test_only_discard_visible_unsupported_residue(self):
        base=dict(supported=5,background=3803,visible=3808,vertices=15,diameter=5.85,crossings=0)
        self.assertTrue(residue(base))
        for delta in [dict(visible=0),dict(vertices=25),dict(supported=7),dict(diameter=6.26),dict(background=500)]:
            self.assertFalse(residue(dict(base,**delta)))
        self.assertTrue(residue(dict(base,visible=89,supported=0,background=89,diameter=2.,crossings=8)))

    def test_rotation_about_grip_preserves_interpolated_motion(self):
        skin=toy_skin()
        skin.names[-1]="Basket"
        mesh=trimesh.util.concatenate([trimesh.creation.box(),trimesh.creation.box().apply_translation([2,0,0])])
        skin.ids=np.tile(skin.ids[0],(16,1))
        skin.weights=np.tile(skin.weights[0],(16,1))
        skin.ids[8:]=[1,0,0,0]
        skin.weights[8:]=[1,0,0,0]
        r=Rotation.from_rotvec([.1,-.3,.07]).as_matrix()
        updated,new=rebind(mesh,skin,8,1,r,np.array([.1,.2,.3]))
        def replay(m,s):
            rot,pos=subposes(s)
            return replace(s,world=rot,pos=pos).points(m.vertices)
        self.assertGreater(np.linalg.norm(mesh.vertices-updated.vertices),.1)
        np.testing.assert_allclose(replay(mesh,skin),replay(updated,new),atol=1.e-7)
        np.testing.assert_array_equal(mesh.faces,updated.faces)
        with self.assertRaises(ValueError):rebind(mesh,skin,9,1,r,np.ones(3))
        with self.assertRaises(ValueError):rebind(mesh,skin,8,1,-r,np.ones(3))

    def test_registered_line_is_attached_at_both_ends(self):
        item=dict(max_pairs=[0,0,0],rigid_error_px=.0001,cap_gap_px=.4,cap_distances_px=[[.1,.4],[.3,.2]])
        row=dict(reference="same",samples=2,peak_pairs=0,hits=0,total_pairs=0,loop=0.,guided=True,
                 topology=dict(boundary_edges=0,edges_over_two_faces=0,**{"rest_area_under_1e-12_m2":0}),
                 after=dict(mean=.97,worst=.94,bottom=.95,rgb_mae=17.),
                 detail=dict(before=dict(pixels=28),after=dict(recall=.95,iou=.91)),feature=item)
        self.assertEqual(regressions(row,row),[])
        for diff in [dict(max_pairs=[0,1,0]),dict(cap_gap_px=.3),dict(cap_distances_px=[]),
                     dict(cap_gap_px=2.,cap_distances_px=[[.1,2.],[.2,.3]]),dict(cap_distances_px=[[.4],[.4]])]:
            self.assertTrue(regressions(row,dict(row,feature=dict(item,**diff))))
        legacy=dict(item)
        legacy.pop("cap_gap_px")
        self.assertTrue(regressions(row,dict(row,guided=False,feature=legacy)))

    def test_bind_measurement_is_tied_to_glb_and_epsilon(self):
        a,b="a"*64,"b"*64
        review=dict(candidates=["new","latest"],variants=dict(unit=[
            dict(version="old",topology={}),dict(version="main",topology={}),
            dict(version="new",topology={}),dict(version="latest",topology=dict(rest_crossing_pairs=0))]))
        self.assertEqual(cases(review),[("main","unit"),("new","unit")])
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"bind_checks").mkdir()
            path=root/"bind_checks"/(a+".json")
            self.assertIsNone(result(root,a))
            for digest,eps in [(b,.000001),(a,.001)]:
                path.write_text(json.dumps(dict(glb=digest,epsilon_m=eps)))
                with self.assertRaises(ValueError):result(root,a)
            path.write_text(json.dumps(dict(glb=a,epsilon_m=.000001,rest_crossing_pairs=4)))
            self.assertEqual(result(root,a)["rest_crossing_pairs"],4)
            with self.assertRaises(ValueError):result(root,"../bad")

    def test_extra_pressure_wraps_the_walk_and_leaves_scores_unweighted(self):
        scores=torch.full((5,32),.98)
        scores[0,0]=.80
        gain=focus_gain(scores,0,10.).flatten()
        self.assertAlmostEqual(gain[0].item(),1.55/1.5,places=5)
        self.assertAlmostEqual(gain[-1].item(),.25*gain[0].item())
        self.assertEqual(gain[2].item(),0.)
        self.assertEqual(focus_gain(scores,1,10.).sum().item(),0.)
        self.assertAlmostEqual(scores[0,0].item(),.80)

    def test_batch_scores_preserve_view_and_phase_order(self):
        obj=Silhouettes.__new__(Silhouettes)
        obj.n=3
        obj.cams=torch.zeros((2,3,4))
        # Expanded view avoids allocating the raster buffers in this test.
        orig=torch.arange(10,dtype=torch.float).reshape(5,2)
        obj._slice=lambda xyz,limit,cams,data,fine:(2*xyz,data[:,:,0,0])
        x=torch.randn((5,3,3))
        for size in (2,2380):
            obj.sdf=orig[:,:,None,None].expand(5,2,size,size)
            grad,raw=obj.forces(x,per_view=True)
            self.assertTrue(torch.equal(raw,orig))
            self.assertTrue(torch.equal(grad,x*2))
            self.assertEqual(obj.forces(x)[1].item(),orig.mean().item())

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA required")
    def test_profile_improves_discrete_coverage_without_extra_background(self):
        samples=[]
        ring=.5*np.cos(np.arange(12)*np.pi/6)
        for t in np.linspace(.05,.95,24):
            for sign in (-1,1):
                for v in np.arange(.43,.64,.005):
                    samples.append([t,v,float(v<=.53),*(sign*ring)])
        section,r=fit(np.array(samples),steps=60)
        self.assertEqual(section.shape,(8,12))
        self.assertGreater(r["hits"],r["initial_hits"])
        self.assertGreater(r["iou"],r["initial_iou"])
        self.assertLessEqual(np.abs(section-1.).max(),.115)


class GaitTests(unittest.TestCase):
    @staticmethod
    def band(n=24):
        from refine_fit import Skin
        z=np.arange(-15.,16.,3.)
        a=2*np.pi*np.arange(n)/n
        x=np.stack((8*np.cos(a),8*np.sin(a)),axis=1)
        v=np.vstack([np.column_stack((x,np.full(n,h))) for h in z])
        v=np.vstack([v,[0,0,z[0]],[0,0,z[-1]]])
        faces=[]
        for i in range(n):
            j=(i+1)%n
            for k in range(len(z)-1):
                u,w=i+k*n,j+k*n
                faces.extend([[u,w,w+n],[u,w+n,u+n]])
            faces.extend([[len(v)-2,j,i],[len(v)-1,i+(len(z)-1)*n,j+(len(z)-1)*n]])
        m=trimesh.Trimesh(v,faces,process=False)
        s=Skin(["Root","Surface.001"],[-1,0],np.zeros((2,3)),np.ones((2,3)),
               np.tile([0,1,0,0],(len(v),1)),np.tile([.3,.7,0.,0.],(len(v),1)),
               np.tile(np.eye(3),(3,2,1,1)),np.zeros((3,2,3)))
        return m,s

    def test_transfer_keeps_one_watertight_component_and_global_key_motion(self):
        from refine_splice import splice
        m,s=self.band(23)
        b,r=self.band(26)
        s.pos[1,1]=[.8,.4,.1]
        r.pos[2,1]=[-.1,-.4,.4]
        new,skin,a=splice((m,s),(b,r),4.5,-4.5)
        self.assertTrue(new.is_volume and new.is_watertight and new.is_winding_consistent)
        self.assertEqual((new.euler_number,new.body_count),(2,1))
        self.assertEqual(a["added"],sum(a["rings"]))
        self.assertEqual(skin.parents.count(-1),1)
        self.assertEqual(len(set(skin.names)),len(skin.names))
        self.assertTrue(np.allclose(skin.weights.sum(1),1.))
        key=skin.points(new.vertices)
        self.assertTrue(np.allclose(key[:,new.vertices[:,2]>14],s.points(m.vertices)[:,m.vertices[:,2]>14]))
        self.assertTrue(np.allclose(key[:,new.vertices[:,2]<-14],r.points(b.vertices)[:,b.vertices[:,2]<-14]))
        self.assertTrue(np.allclose(subposes(skin)[1][::4],skin.pos))

    def test_waist_rejects_bad_rings_or_incompatible_donors(self):
        from refine_splice import splice,transfer,merge
        a=self.band()
        with self.assertRaises(ValueError):splice(a,a,0,1)
        with self.assertRaises(ValueError):splice(a,a,81,75)
        with self.assertRaises(ValueError):transfer(a,"source/elephant",{"name":"villager_hunter_carry"},None,())
        with self.assertRaises(ValueError):merge(a[1],replace(a[1],world=a[1].world[:-1]))
        with self.assertRaises(ValueError):merge(a[1],replace(a[1],names=["x"]*255))

    def test_reroot_preserves_all_keys_and_anatomical_chains(self):
        from refine_bend import reroot
        _,s=self.band()
        w=np.tile(np.eye(3),(3,5,1,1))
        w[:,1]=Rotation.from_euler("z",[0.,93.,-30.],degrees=True).as_matrix()
        p=np.zeros((3,5,3))
        p[:,2,0]=3.
        s=replace(s,names=["Root","Surface.001","Surface.002","Thigh.R","Shin.R"],
                  parents=[-1,0,1,0,3],pos=p,world=w)
        new=reroot(s,range(1,5))
        self.assertEqual(new.parents,[-1,0,0,0,3])
        self.assertEqual(s.parents,[-1,0,1,0,3])
        for a,b in zip(subposes(s),subposes(new)):
            self.assertTrue(np.allclose(a[::4],b[::4]))
        self.assertGreater(np.linalg.norm(subposes(s)[1][2,2]-subposes(new)[1][2,2]),.1)

    def test_finer_samples_cannot_lose_contacts_or_come_from_another_rig(self):
        from refine_dense import result
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            key="f"*64
            def publish(k,hit):
                counts=[0]*k
                counts[hit]=2
                obj=dict(glb=key,counts=counts,substeps=k,period=1,samples=k,rest=0,
                         loop_m=0.,peak=2,hits=1,total=2)
                out=root/"dense"/str(k)/(key+".json")
                out.parent.mkdir(parents=True,exist_ok=True)
                out.write_text(json.dumps(obj))
            self.assertIsNone(result(root,key,[0]*4,0))
            publish(8,3)
            self.assertEqual(result(root,key,[0]*4,0)["peak"],2)
            publish(16,6)
            self.assertEqual(result(root,key,[0]*4,0)["samples"],16)
            publish(16,7)
            with self.assertRaises(ValueError):result(root,key,[0]*4,0)
            with self.assertRaises(ValueError):result(root,key,[0,0,1,0],0)
            with self.assertRaises(ValueError):result(root,key,[0]*4,1)
            with self.assertRaises(ValueError):result(root,"../bad",[0]*4,0)

    def test_cuda_screen_selects_unchecked_clean_models_and_counts_hidden_hits(self):
        from refine_screen import pending,summarize
        row=dict(name="a",version="v1",topology=dict(rest_crossing_pairs=0),peak_pairs=0)
        review=dict(variants={"a":[row],"b":[dict(row,name="b",peak_pairs=2)],
                                "c":[dict(row,name="c",dense=dict(peak=0,substeps=16))],
                                "d":[dict(row,name="d",dense=dict(peak=0,substeps=8))]})
        self.assertEqual(list(pending(review)),[("a","v1"),("d","v1")])
        counts=[0,3,7,0]+[0]*12
        summary=summarize("a","v1","a"*64,counts)
        self.assertEqual((summary["hits"],summary["peak"],summary["total"]),(2,7,10))
        with self.assertRaises(ValueError):summarize("a","v1","",counts[:-1])
        with self.assertRaises(ValueError):list(pending(dict(review,pending=["other"])))

    def test_dense_replay_allows_only_matching_older_bind_checks(self):
        from refine_dense import rest_count
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            key="1"*64
            self.assertEqual(rest_count(root,dict(rest_crossing_pairs=2),key),2)
            with self.assertRaises(ValueError):rest_count(root,dict(faces=10),key)
            p=root/"bind_checks"/(key+".json")
            p.parent.mkdir()
            p.write_text(json.dumps(dict(glb=key,epsilon_m=1.e-6,rest_crossing_pairs=3,topology=dict(faces=10))))
            self.assertEqual(rest_count(root,dict(faces=10),key),3)
            with self.assertRaises(ValueError):rest_count(root,dict(faces=11),key)

    def test_alert_on_subframe_crossings_hidden_between_quarters(self):
        row=dict(reference="same",samples=180,peak_pairs=0,hits=0,total_pairs=0,loop=0.,
                 topology=dict(boundary_edges=0,edges_over_two_faces=0,**{"rest_area_under_1e-12_m2":0}),
                 after=dict(mean=.98,worst=.94,bottom=.95,rgb_mae=17.))
        less=dict(row,dense=dict(substeps=8,peak=0))
        more=dict(row,dense=dict(substeps=16,peak=0))
        self.assertTrue(regressions(more,row))
        self.assertTrue(regressions(more,less))
        self.assertTrue(regressions(row,dict(row,dense=dict(substeps=8,peak=1))))
        self.assertEqual(regressions(less,more),[])

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA required")
    def test_bind_check_leaves_clean_geometry_alone(self):
        from refine_subframe import repair
        m,s=self.band()
        for k in (4,8,16):
            updated,log=repair(m,s,lambda x:None,include_rest=True,substeps=k)
            self.assertEqual(log,[[0,0,0,0]])
            self.assertIs(m,updated)
        with self.assertRaises(ValueError):repair(m,s,lambda x:None,substeps=3)


if __name__=="__main__":
    unittest.main()