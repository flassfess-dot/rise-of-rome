"""Small independent checks for the sprite-to-rig refinement stage."""
import unittest
from types import SimpleNamespace
from pathlib import Path
from refine_suite import worker_command,source_cases
import numpy as np
from PIL import Image
import torch
import trimesh

from refine_source import split_blocks, PixelCentre, temporal_drift
from refine_shape import reduce_closed, ROOT
from refine_legs import leg_transforms, skin_points
from refine_wheels import periodic
from refine_horse import transforms,team_tracks
from refine_contours import Kernels, gpu, edge_faces, distance_images, signed_distance
from refine_contact import Contact, detect
from refine_detail import thin_region
from refine_color import refine, sample_indices
from refine_tune import quaternion_step
from refine_subframe import subposes, affine, repair
from refine_team import fix_platform, Clearance
from refine_split import refine as densify, triangles
from refine_rollback import blend_local, neighborhood, recover
from refine_consistency import conflicts
from refine_fit import Skin


def toy_skin():
    from scipy.spatial.transform import Rotation
    rotation=Rotation.from_euler("z",[170.,-170.],degrees=True).as_matrix()
    world=np.repeat(rotation[:,None],2,axis=1)
    joints=np.array([[0.,0.,0.],[2.,0.,0.]])
    pos=np.einsum("tij,kj->tki",rotation,joints)
    ids=np.tile([0,1,0,0],(4,1))
    w=np.tile([.7,.3,0.,0.],(4,1))
    return Skin(["Root","Child"],[-1,0],joints,joints+1,ids,w,world,pos)


class RegistrationTests(unittest.TestCase):
    def test_duplicate_inside_direction(self):
        delta=[0,3,4,0,4,19,3,4,5,21,4,3,3]
        result,bounds=split_blocks(delta,4,3)
        self.assertEqual(bounds,[0,5,9,13])
        self.assertEqual(result[0].tolist(),[0,1,2,4])
        self.assertEqual(len(np.unique(result)),12)

    def test_earlier_member_can_be_extra(self):
        delta=[0,2,5,1,3,30,4,4,3]
        skip=[0,0,4,2,7,30,30,4,4]
        result,_=split_blocks(delta,4,2,skip)
        self.assertEqual(result[0].tolist(),[0,1,3,4])

    def test_reject_incomplete_sheet(self):
        with self.assertRaises(ValueError):
            split_blocks([0]*31,1)

    def test_specific_family_dispatch(self):
        for name,script in [("bowman","thin"),("improved_bowman","thin"),
                            ("composite_bowman","thin"),("chariot","wheels"),
                            ("scythed_chariot","wheels"),("cavalry","tune"),("villager_forager","basket"),
                            ("villager_forager_carry","basket"),("villager_farmer_carry","basket"),
                            ("shortsword","tune")]:
            cmd=worker_command(Path("scripts"),"example",name,243)
            self.assertEqual(Path(cmd[2]).name,"refine_"+script+".py")
            self.assertEqual(cmd[cmd.index("--steps")+1],"243")
            self.assertEqual("--horse" in cmd,name in {"chariot","cavalry","scythed_chariot"})
            self.assertEqual("--separate" in cmd,name=="scythed_chariot")

    def test_drift_that_does_not_close_after_32_views(self):
        # A rolling sequence with a deliberate one-sample drift per view.
        base=np.zeros((60,8,7),dtype=np.uint8)
        base[:,2:6,:]=np.random.default_rng(42).integers(0,255,(60,4,7))
        base=np.maximum(base,base[:,:,::-1])
        seq=np.stack([np.roll(base,-d,axis=0) for d in range(32)])
        self.assertEqual(temporal_drift(seq,0),-1)
        self.assertEqual(temporal_drift(np.repeat(base[None],32,axis=0),0),0)
        # Within each half the drift is clear, but the opposing views show
        # identical frames. Reject the correction in that case.
        seq[16:]=seq[:16]
        self.assertEqual(temporal_drift(seq,0),0)

    def test_verified_parents_and_family_routing(self):
        names=["gazelle","villager_lumber","cavalry"]
        cases=["old/cavalry","earlier/gazelle"]
        self.assertEqual(list(source_cases("new",cases,names).items()),[("cavalry","old"),("gazelle","earlier")])
        for bad in [["old/cavalry","old/cavalry"],["../cavalry"],["old/unknown"],["new/gazelle"]]:
            with self.assertRaises(ValueError):source_cases("new",bad,names)
        args=worker_command(Path("scripts"),"new","cavalry",240,"old")
        self.assertEqual(Path(args[2]).name,"refine_polish.py")
        self.assertIn("--export",args)
        self.assertEqual(args[args.index("--parent")+1],"old")

    def test_continuation_can_repair_only(self):
        flags=worker_command(Path("scripts"),"candidate","villager_forager",0,"old",True)
        self.assertIn("--folds",flags)
        self.assertIn("--export",flags)
        self.assertEqual(flags[flags.index("--steps")+1],"0")
        with self.assertRaises(ValueError):
            worker_command(Path("."),"new","axeman",0,None,True)

    def test_ignore_regressions_even_when_average_improves(self):
        from refine_review import regressions
        a=dict(reference="same",samples=180,peak_pairs=4,hits=10,total_pairs=32,loop=0.,
               topology=dict(boundary_edges=0,edges_over_two_faces=0,**{"rest_area_under_1e-12_m2":0}),
               after=dict(mean=.97,worst=.94,bottom=.95,rgb_mae=17.))
        improved=dict(a,after=dict(a["after"],mean=.98))
        self.assertEqual(regressions(a,improved),[])
        for edit in [dict(reference="other"),dict(hits=11),dict(total_pairs=33),dict(peak_pairs=5),
                     dict(topology={}),dict(loop=.02),dict(samples=179)]:
            self.assertTrue(regressions(a,dict(improved,**edit)))
        for key,val in [("bottom",.94),("worst",.93),("rgb_mae",17.1)]:
            self.assertTrue(regressions(a,dict(improved,after=dict(improved["after"],**{key:val}))))
        item=dict(max_pairs=[4,0,0],rigid_error_px=.0001,grip_worst_px=.3)
        held=dict(a,carried=item)
        self.assertTrue(regressions(held,improved))
        self.assertFalse(regressions(held,dict(improved,carried=item)))
        self.assertTrue(regressions(held,dict(improved,carried=dict(item,max_pairs=[1,1,0]))))

    def test_repaint_verifies_uv_geometry_and_animation(self):
        from refine_paint import check_equal
        data=[np.array([value]) for value in (1,2,3,4)]
        check_equal(data,[*data[:3],np.array([9])])
        for k in range(3):
            copy=list(data)
            copy[k]=np.zeros(1)
            with self.assertRaises(ValueError):check_equal(data,copy)

    def test_reject_loss_of_visible_line(self):
        from refine_review import regressions
        a=dict(reference="same",samples=180,peak_pairs=4,hits=10,total_pairs=32,loop=0.,
               topology=dict(boundary_edges=0,edges_over_two_faces=0,**{"rest_area_under_1e-12_m2":0}),
               after=dict(mean=.97,worst=.94,bottom=.95,rgb_mae=17.),
               detail=dict(before=dict(pixels=28),after=dict(recall=.95,iou=.91)))
        self.assertTrue(regressions(a,a))
        checked=dict(a,feature=dict(max_pairs=[2,2,0],rigid_error_px=.0001))
        self.assertEqual(regressions(a,checked),[])
        for score in [dict(iou=.90,recall=.96),dict(iou=.92,recall=.94)]:
            self.assertTrue(regressions(a,dict(checked,detail=dict(a["detail"],after=score))))
        self.assertTrue(regressions(a,dict(checked,feature=dict(max_pairs=[1,1,1],rigid_error_px=.0001))))

    def test_live_gallery_preserves_manual_order_and_checks_each_batch_once(self):
        from refine_suite import gallery_order
        prior=dict(versions=["a","b"],candidates=["test"])
        self.assertEqual(gallery_order(prior,"test"),(["a","b"],["test"]))
        self.assertEqual(gallery_order(prior,"next"),(["a","b"],["test","next"]))
        self.assertEqual(prior["candidates"],["test"])
        with self.assertRaises(ValueError):gallery_order(prior,"b")

    def test_issue_reel_wraps_to_direction_31_and_keeps_complete_cycles(self):
        from refine_highlights import ranges_for
        data=dict(after=dict(view=0),registration=dict(period=45),
                  video=dict(frames=180,starts={"31":135,"0":0,"1":90}))
        self.assertEqual(ranges_for(data,[],True),[(0,90,0),(90,135,1),(135,180,31)])
        data["video"]["starts"]={31:135,0:0,1:90}
        self.assertEqual(ranges_for(data,[31,0],False),[(0,90,0),(135,180,31)])
        data["video"]["frames"]-=1
        with self.assertRaises(ValueError):ranges_for(data,[],True)

    def test_custom_comparison_cannot_replace_the_main_review(self):
        from refine_highlights import reel_name,ranges_for,build
        with self.assertRaises(ValueError):build(["a/test"],title="wheels",priors=[])
        with self.assertRaises(ValueError):build(["a/test"],priors=["b/test"])
        self.assertEqual(reel_name("review",False),"reel_review")
        self.assertEqual(reel_name(None,True),"issues")
        with self.assertRaises(ValueError):reel_name("../review",False)
        data=dict(video=dict(starts={"0":0},frames=45),registration=dict(period=45))
        with self.assertRaises(ValueError):ranges_for(data,[8],False)

    def test_subsampling_above_float_precision(self):
        for n in [16777220,33554432,33554436]:
            ids=sample_indices(n,100,"cpu")
            self.assertLess(int(ids.max()),n)
            self.assertEqual(len(torch.unique(ids)),100)

    def test_thin_mask_is_independent_of_predictions(self):
        image=np.zeros((32,32),bool)
        image[4:24,4:15]=True
        image[12:14,14:28]=True
        area=thin_region(image)
        self.assertFalse(area[:,:17].any())
        self.assertTrue(area[12:14,20:28].all())
        self.assertFalse((area&~image).any())

    def test_grid_convention_does_not_move_pixels(self):
        sample=PixelCentre.__new__(PixelCentre)
        sample.orbit=SimpleNamespace(anchor=(6.5,7.5),canvas_size=16,frames_per_direction=1)
        sample.period=1
        sample.shift=0
        sample.images=[(Image.new("RGBA",(1,1),(255,2,3,255)),2,3)]
        self.assertEqual(sample.frame(0,0).getbbox(),(5,5,6,6))


class GeometryTests(unittest.TestCase):
    def test_component_count_independent_of_face_order(self):
        from refine_carried import item_faces
        faces=np.array([[1,0,2],[6,4,5],[0,2,3],[2,1,3],[3,0,1]])
        np.testing.assert_array_equal(item_faces(faces,3),[False,True,False,False,False])
        with self.assertRaises(ValueError):item_faces(faces,7)
        with self.assertRaises(ValueError):item_faces(faces[:2, :]-[[0,0,0],[1,1,1]],3)

    def test_rigid_load_uses_the_same_animated_control(self):
        from refine_basket import add_basket
        from scipy.spatial.transform import Rotation
        unit=trimesh.creation.icosphere(subdivisions=0)
        rig=toy_skin()
        rig.ids=np.tile(rig.ids,(3,1))
        rig.weights=np.tile(rig.weights,(3,1))
        motion=np.array([[0.,0.,0.],[7.,1.,3.]])
        axes=Rotation.from_euler("z",[45.,120.],degrees=True).as_matrix()
        body=unit.copy().apply_translation([0,0,21.8])
        model,skin=add_basket(body,rig,unit,motion,axes,0)
        self.assertEqual(skin.names[-1],"Basket")
        xyz=skin.points(model.vertices)
        np.testing.assert_allclose(xyz[1,-len(unit.vertices):],unit.vertices@axes[1].T+motion[1],atol=1.e-5)
        np.testing.assert_allclose(xyz[1,0],body.vertices[0]@axes[0]@axes[1].T+motion[1],atol=1.e-5)

    def test_fairing_rejects_reversed_or_collapsed_faces(self):
        from refine_fair import preserve_faces,blend_weights
        base=np.array([[0.,0,0],[1.,0,0],[0.,1.,0],[2.,0,0],[3.,0,0],[2.,1.,0]])
        trial=base.copy()
        trial[2,1]=-1.
        trial[4,0]=2.
        np.testing.assert_array_equal(preserve_faces(base,np.arange(6).reshape(2,3),trial),base)
        ids,w=blend_weights(np.array([[.4,.15,.25,.11,.08,.01]]))
        np.testing.assert_array_equal(ids,[[0,2,1,3]])
        self.assertAlmostEqual(w.sum(),1.)

    def test_fixed_line_remains_on_its_track(self):
        from refine_thin import add_line,continuation
        import tempfile,json
        body=trimesh.creation.icosphere(subdivisions=0)
        rig=toy_skin()
        rig.ids=np.tile(rig.ids,(3,1))
        rig.weights=np.tile(rig.weights,(3,1))
        path=np.array([[[0.,0.,4.],[16.,0.,4.]],[[1.,0.,4.],[1.,16.,4.]]])
        m,rig=add_line(body,rig,path,0,.5)
        seq=SimpleNamespace(period=2,orbit=SimpleNamespace(meters_per_pixel=.01))
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)
            np.save(src/"line-fit.npy",path)
            (src/"detail.json").write_text(json.dumps(dict(radius=.5)))
            data,guard=continuation(src,src,m,rig,seq,False)
            self.assertIsNone(guard)
            np.testing.assert_array_equal(data["paths"],path)
            rig.pos[0,-1,2]+=1
            with self.assertRaises(ValueError):continuation(src,src,m,rig,seq,False)

    def test_small_shell_needs_background_evidence(self):
        from refine_islands import reject
        def case(a,b,c):return reject(dict(supported=a,background=b,visible=c))
        self.assertTrue(case(2,1040,1042))
        self.assertTrue(case(0,4,5))
        self.assertFalse(case(0,0,0))
        self.assertFalse(case(1,34,35))
        self.assertFalse(case(3,1040,1043))
        self.assertFalse(case(0,5,165))

    def test_pruning_preserves_animation_and_protects_small_detail(self):
        from refine_islands import groups,subset
        large=trimesh.creation.icosphere(subdivisions=0)
        vertices=np.array([[0.,0.,0.],[1,0,0],[0,1,0],[0,0,1]])
        tiny=trimesh.convex.convex_hull(vertices).apply_translation([5.,1.,0.])
        mesh=trimesh.util.concatenate((large,tiny))
        skin=toy_skin()
        skin.ids=np.tile(skin.ids,(4,1))
        skin.weights=np.tile(skin.weights,(4,1))
        parts=groups(mesh,skin)
        self.assertEqual(len(parts),1)
        result,rig=subset(mesh,skin,parts)
        np.testing.assert_array_equal(result.faces,large.faces)
        np.testing.assert_allclose(rig.points(result.vertices),skin.points(mesh.vertices)[:,:12])
        with self.assertRaises(ValueError):subset(mesh,skin,[np.array([0,2])])
        skin.names[-1]="Detail.Fine"
        self.assertFalse(groups(mesh,skin))

    def test_holes_survive_reduction(self):
        ROOT.mkdir(exist_ok=True,parents=True)
        surface=trimesh.creation.torus(major_radius=3.,minor_radius=.4)
        result=reduce_closed(surface,570)
        self.assertTrue(result.is_volume)
        self.assertEqual(result.euler_number,0)
        self.assertEqual(result.body_count,1)
        self.assertLessEqual(len(result.faces),570)
        self.assertEqual(len(edge_faces(result.faces))*2,len(result.faces)*3)

    def test_kinematics_and_bind_pose(self):
        for count,segments,solver in [(2,3,leg_transforms),(4,4,transforms),(8,4,transforms)]:
            chain=np.zeros((3,count,segments+1,3))
            chain[:,:,:,2]=np.arange(segments+1)
            chain[1]=chain[1]@np.array([[1,0,0],[0,0,-1],[0,1,0]])
            chain[:,:,0:,1]+=np.arange(count)[None,:,None]*5
            joints,tips,world,pos=solver(chain,0)
            parent=np.einsum("tkij,kj->tki",world,tips-joints)+pos
            np.testing.assert_allclose(parent.reshape(3,count,segments,3),chain[:,:,1:])
            ids=np.arange(len(joints))[:,None]
            xyz=skin_points(tips,ids,np.ones(ids.shape),joints,world,pos)
            np.testing.assert_allclose(xyz[0],tips)
            np.testing.assert_allclose(xyz,parent)

    def test_dual_team_does_not_share_leg_centres(self):
        tracks=np.zeros((3,4,5,3))
        tracks[:,:,:,2]=np.arange(5)
        tracks[:,:,:,0]=np.array([16.,16.,-16.,-16.])[None,:,None]
        tracks[:,:,:,1]=np.array([-140.,-35.,-140.,-35.])[None,:,None]
        team=team_tracks(tracks)
        self.assertEqual(team.shape,(3,8,5,3))
        self.assertTrue((team[:,:4,:,0]<0).all())
        self.assertTrue((team[:,4:,:,0]>0).all())
        self.assertEqual(len(np.unique(team[0,:,-1],axis=0)),8)
        np.testing.assert_array_equal(np.diff(team,axis=2)[:,:4],np.diff(tracks,axis=2))

    def test_parent_space_short_arc_and_loop(self):
        skin=toy_skin()
        r,p=subposes(skin,4)
        np.testing.assert_allclose(r[::4],skin.world,atol=1.e-10)
        np.testing.assert_allclose(p[::4],skin.pos,atol=1.e-10)
        np.testing.assert_allclose(np.linalg.norm(p[:,1]-p[:,0],axis=1),2.)
        np.testing.assert_allclose(p[[2,6],1],np.tile([-2.,0.,0.],(2,1)),atol=1.e-10)
        np.testing.assert_allclose(r[:,0],r[:,1],atol=1.e-10)

    def test_edge_patterns_have_no_cracks(self):
        mesh=trimesh.creation.icosphere(subdivisions=0)
        edges=edge_faces(mesh.faces)
        rng=np.random.default_rng(42)
        for n in range(len(edges)+1):
            chosen=rng.permutation(len(edges))[:n]
            v,f=triangles(np.asarray(mesh.vertices),np.asarray(mesh.faces),edges,chosen)
            output=trimesh.Trimesh(v,f,process=False)
            self.assertTrue(output.is_volume)
            self.assertEqual(len(f),len(mesh.faces)+2*n)
            self.assertAlmostEqual(mesh.volume,output.volume)
            self.assertEqual(mesh.euler_number,output.euler_number)

    def test_skin_subdivision_preserves_motion(self):
        mesh=trimesh.creation.icosphere(subdivisions=0,radius=4.)
        skin=toy_skin()
        skin.ids=np.tile(skin.ids,(3,1))
        skin.weights=np.tile(skin.weights,(3,1))
        updated,new=densify(mesh,skin,18,lambda _:None)
        self.assertEqual(len(updated.vertices),30)
        self.assertEqual(new.names,skin.names)
        np.testing.assert_allclose(new.weights.sum(1),1)
        self.assertTrue((new.weights>=0.).all())
        posed=new.points(updated.vertices)
        np.testing.assert_allclose(posed[:,:12],skin.points(mesh.vertices))
        expected=np.einsum("tij,vj->tvi",skin.world[:,0],updated.vertices)
        np.testing.assert_allclose(posed,expected,atol=1.e-10)

    def test_local_revert_does_not_change_other_keys(self):
        skin,baseline=toy_skin(),toy_skin()
        baseline.pos+=2.
        baseline.world=baseline.world[::-1]
        mix=np.zeros(skin.pos.shape[:2])
        mix[0,1]=1.
        pose=blend_local(skin,baseline,mix)
        np.testing.assert_allclose(pose.world[0,1],baseline.world[0,1],atol=1.e-10)
        np.testing.assert_allclose(pose.pos[0,1],baseline.pos[0,1])
        np.testing.assert_allclose(pose.world[mix==0],skin.world[mix==0])
        np.testing.assert_allclose(pose.pos[mix==0],skin.pos[mix==0])

    def test_neighborhood_cannot_jump_between_shells(self):
        faces=np.array([[0,1,2],[1,2,3],[4,5,6]])
        weight=neighborhood(faces,np.arange(7)==0)
        np.testing.assert_allclose(weight[:,0],[1.,1.,1.,.75,0.,0.,0.])

    def test_platform_is_rigid_below_driver(self):
        skin=toy_skin()
        skin.names.append("Detail.Frame")
        fix_platform(skin,np.arange(3),np.array([60.,117.,150.]))
        np.testing.assert_allclose(skin.weights.sum(1),1)
        np.testing.assert_allclose(skin.weights[:,0],[1.,.5,.7,.7])
        np.testing.assert_array_equal(skin.ids[:,0],[2,2,0,0])

    def test_team_clearance_pushes_in_opposite_directions(self):
        cost=Clearance([SimpleNamespace(vertices=[0])]*3)
        p=torch.tensor([[[-1.,-40.,107.],[1.,-40.,107.],[0.,75.,40.]]],requires_grad=True)
        loss=cost(p)
        loss.backward()
        self.assertGreater(float(p.grad[0,0,0]),0.)
        self.assertLess(float(p.grad[0,1,0]),0.)
        self.assertEqual(float(cost(p.detach()-.25*p.grad)),0.)

    def test_carriage_continuation_keeps_wheel_checks(self):
        for name in ("chariot","chariot_archer","scythed_chariot"):
            args=worker_command(Path("."),"after",name,125,"before",True)
            self.assertEqual(Path(args[2]).name,"refine_carriage.py")
            self.assertEqual(args[args.index("--parent")+1],"before")

    def test_support_protects_real_fragments(self):
        from refine_rolling import redundant_shell
        shell=dict(vertices=12,supported=700,background=20,crossings=1600)
        self.assertFalse(redundant_shell(shell))
        self.assertFalse(redundant_shell(dict(shell,crossings=0,supported=0)))
        self.assertTrue(redundant_shell(dict(shell,supported=5)))
        self.assertTrue(redundant_shell(dict(shell,vertices=4,supported=1,background=62,crossings=0)))

    def test_measured_wheel_holes(self):
        from refine_rolling_audit import count_openings
        torus=trimesh.creation.torus(major_radius=4.,minor_radius=.4)
        self.assertEqual(count_openings(torus.faces),1)
        self.assertEqual(count_openings(trimesh.creation.icosphere(subdivisions=0).faces),0)
        with self.assertRaises(ValueError):count_openings(torus.faces[:-1])

    def test_rolling_rigid_transform_and_interpolated_angle(self):
        from refine_rolling_audit import fit_rotation,rolling_motion
        from scipy.spatial.transform import Rotation
        raw=np.random.default_rng(1).normal(size=(32,3))
        raw-=raw.mean(0)
        clock=Rotation.from_euler("x",np.linspace(0,360,181),degrees=True).as_matrix()
        poses=[]
        for r in clock:
            rotated=raw@r+[1.,2.,3.]
            m,error=fit_rotation(raw,rotated-rotated.mean(0))
            self.assertLess(error,1.e-10)
            poses.append(m)
        measured=rolling_motion(np.array(poses))
        self.assertAlmostEqual(measured["turns"],1.)
        self.assertLess(measured["max_step_error_deg"],1.e-10)
        poses[4]=poses[2]
        self.assertGreater(rolling_motion(np.array(poses))["max_step_error_deg"],3.)
        changed=raw.copy()
        changed[0,0]+=.2
        self.assertGreater(fit_rotation(raw,changed)[1],.1)

    def test_wheel_review_refuses_bad_motion_or_lost_spokes(self):
        from refine_review import regressions
        base=dict(reference="same",samples=180,peak_pairs=4,hits=10,total_pairs=32,loop=0.,
                  topology=dict(boundary_edges=0,edges_over_two_faces=0,**{"rest_area_under_1e-12_m2":0}),
                  after=dict(mean=.97,worst=.94,bottom=.95,rgb_mae=17.),
                  wheels=dict(source=dict(spokes=8),refined=dict(spokes=8,turns=1.),profile_mae_after=.06))
        angle=dict(turns=1.,max_step_error_deg=.0002)
        check=dict(axis_dot=1.,max_pairs=[1,0,0,0,0,0,0],rigid_error_px=.0001,
                   openings=[8,8],rotation=[angle,angle])
        self.assertTrue(regressions(base,base))
        self.assertFalse(regressions(base,dict(base,rolling=check)))
        bad=dict(base["topology"],rest_crossing_pairs=1)
        self.assertTrue(regressions(base,dict(base,rolling=check,topology=bad)))
        for delta in [dict(axis_dot=-1.),dict(max_pairs=[0,0,1,0,0,0,0]),dict(openings=[8,7]),dict(rigid_error_px=.08),
                      dict(rotation=[angle,dict(angle,turns=.9)])]:
            self.assertTrue(regressions(base,dict(base,rolling=dict(check,**delta))))

    def test_wheel_phase_has_direction(self):
        for spokes in [6,8]:
            theta=np.linspace(0,np.pi,360,endpoint=False)
            angle=np.arange(45)*(2*np.pi/45)
            data=np.array([.5+.4*np.cos(spokes*(theta[None]+s*angle[:,None])) for s in [1,-1]])
            metrics=periodic(data)
            self.assertEqual(spokes,metrics["spokes"])
            self.assertAlmostEqual(metrics["turns"],1)
            self.assertAlmostEqual(metrics["step"],8)

    def test_rotations_are_proper(self):
        q=torch.tensor([[.03,.01,-.1],[.5,.4,.3],[0.,0.,0.]])
        rot=quaternion_step(q)
        torch.testing.assert_close(rot@rot.mT,torch.eye(3).expand(3,3,3))
        torch.testing.assert_close(torch.linalg.det(rot),torch.ones(3))


@unittest.skipUnless(torch.cuda.is_available(),"CUDA required")
class CudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k=Kernels()

    def test_distances_match_scipy(self):
        alpha=np.zeros((4,65,65),dtype=np.uint8)
        alpha[0,:20,15:35]=255
        alpha[1,32,32]=128
        alpha[2,::2]=255
        alpha[3]=np.random.default_rng(42).integers(0,256,(65,65))
        dest=torch.empty(alpha.shape,dtype=torch.float32,device="cuda")
        distance_images(self.k,alpha,dest)
        expected=np.clip(np.stack([signed_distance(row) for row in alpha]),-7.5,7.5)
        np.testing.assert_allclose(dest.cpu().numpy(),expected,atol=1.e-6)

    def test_affine_replay_matches_rig(self):
        skin=toy_skin()
        v=np.arange(12).reshape(4,3)/4.
        matrix=affine(skin).cpu().numpy()
        replay=np.einsum("tnij,nj->tni",matrix,np.column_stack([v,np.ones(len(v))]))
        np.testing.assert_allclose(replay[::4],skin.points(v),atol=1.e-6)
        np.testing.assert_allclose(replay[2],v*[-1.,-1.,1.],atol=1.e-6)

    def test_repair_does_not_change_clean_rig(self):
        mesh=trimesh.creation.icosphere(subdivisions=0)
        skin=toy_skin()
        skin.weights=np.tile(skin.weights,(3,1))
        skin.ids=np.tile(skin.ids,(3,1))
        out,counts=repair(mesh,skin,lambda _:None)
        self.assertEqual(counts,[[0,0,0]])
        np.testing.assert_array_equal(out.vertices,mesh.vertices)

    def test_clean_surface_is_unchanged_by_fairing(self):
        from refine_fair import fair,Replay
        mesh=trimesh.creation.icosphere(subdivisions=0)
        skin=toy_skin()
        skin.weights=np.tile(skin.weights,(3,1))
        skin.ids=np.tile(skin.ids,(3,1))
        np.testing.assert_allclose(Replay(mesh,skin).xyz[::4].cpu().numpy(),skin.points(mesh.vertices),atol=1.e-6)
        result,binding,info=fair(mesh,skin,lambda _:None)
        self.assertIs(result,mesh)
        self.assertIs(binding,skin)
        self.assertEqual(info["after"],(0,0))

    def test_hinges_include_rest_keys_and_immutable_wheels(self):
        from refine_hinges import untangle,resolve
        mesh=trimesh.creation.icosphere(subdivisions=1)
        mesh=trimesh.util.concatenate((mesh,mesh.copy().apply_translation([2.4,.05,0.])))
        n=len(mesh.vertices)
        joints=np.array([[0.,0.,0.],[2.4,.05,0.]])
        ids=np.zeros((n,4),int)
        ids[n//2:,0]=1
        weights=np.zeros_like(ids,float)
        weights[:,0]=1.
        skin=Skin(["Root","Wheel.L"],[-1,0],joints,joints+1,ids,weights,
                  np.tile(np.eye(3),(6,2,1,1)),np.tile(joints,(6,1,1)))
        out,_,history=resolve(mesh,skin,lambda _:None)
        self.assertIs(out,mesh)
        self.assertEqual(history[0]["after"],(0,0,0))
        skin.pos[3,1,0]=1.91
        stages=[]
        trial,pose,record=untangle(mesh,skin,stages.append,iterations=66,protected=[0])
        self.assertGreater(record["before"][0],0)
        self.assertEqual(record["after"],(0,0,0))
        np.testing.assert_array_equal(mesh.vertices[n//2:],trial.vertices[n//2:])
        np.testing.assert_array_equal(mesh.vertices[0],trial.vertices[0])
        np.testing.assert_array_equal(mesh.faces,trial.faces)
        np.testing.assert_array_equal(skin.pos,pose.pos)
        np.testing.assert_array_equal(skin.ids,pose.ids)
        np.testing.assert_allclose(pose.weights.sum(1),1.)

    def test_source_disagreement_across_cameras(self):
        cams=np.repeat(np.eye(3,4)[None],32,axis=0)
        masks=np.zeros((32,15,15),bool)
        masks[:,4,4]=True
        masks[0,11,11]=True
        masks[1:12,10,10]=True  # inside the one-pixel tolerance
        rays,votes=conflicts(self.k,cams,masks,[0],20)
        np.testing.assert_array_equal(rays,[[0,4,4],[0,11,11]])
        np.testing.assert_array_equal(votes,[0,20])
        _,empty=conflicts(self.k,cams,masks,[],20)
        self.assertEqual(len(empty),0)

    def test_rollback_restores_an_isolated_joint_motion(self):
        from dataclasses import replace
        left=trimesh.creation.icosphere(subdivisions=0,radius=1.)
        right=left.copy().apply_translation([4.,0.,0.])
        mesh=trimesh.util.concatenate((left,right))
        joints=np.array([[0.,0.,0.],[4.,0.,0.]])
        ids=np.zeros((len(mesh.vertices),4),dtype=int)
        ids[len(left.vertices):,0]=1
        weights=np.zeros_like(ids,dtype=float)
        weights[:,0]=1.
        rig=Skin(["Root","Surface.001"],[-1,0],joints,joints+1,ids,weights,
                 np.tile(np.eye(3),(6,2,1,1)),np.tile(joints,(6,1,1)))
        moved=replace(rig,pos=rig.pos.copy())
        moved.pos[3,1]=[1.2,.1,.1]
        logs=[]
        result,restored=recover(mesh,moved,mesh,rig,logs.append)
        self.assertGreater(logs[0][1],0)
        self.assertEqual(logs[-1][-1],0)
        self.assertGreater(restored.pos[3,1,0],2.)
        np.testing.assert_allclose(restored.pos[0],rig.pos[0])
        np.testing.assert_array_equal(result.faces,mesh.faces)

    def test_shared_atlas(self):
        src=np.zeros((16,16,3),np.uint8)
        rays=gpu(np.tile([.5,.5,20,40,60],(200,1)))
        out=refine(src,rays,passes=15)
        self.assertLess(abs(out[7,7].astype(float)-[20,40,60]).max(),3)
        self.assertEqual(out[0,0].sum(),0)

    def test_texture_diffusion_damps_noise_but_preserves_edges(self):
        src=np.zeros((16,16,3),np.uint8)
        src[:,8:]=200
        src[8,4]=20
        rays=gpu(np.tile([.9,.2,200,200,200],(50,1)))
        out=refine(src,rays,passes=4,diffusion=.65,anchor=.03)
        self.assertLess(out[8,4,0],src[8,4,0])
        self.assertGreater(int(out[6,8,0])-int(out[6,7,0]),120)
        self.assertEqual(out[6,14,0],200)

    def test_zbuffer_and_atlas_lookup(self):
        src=gpu([[0,0,1],[4,0,1],[0,4,1],[0,0,5],[4,0,5],[0,4,5]])
        camera=gpu([[1,0,0,0],[0,1,0,0],[0,0,1,0]])
        indices=gpu([[0,1,2],[3,4,5]],torch.int32)
        tex=gpu([[1,1],[1,1],[1,1],[0,0],[1,0],[0,1]])
        coords=torch.full((5,5,2),-1.,device="cuda")
        uv=torch.empty_like(src)
        z=torch.zeros((5,5),dtype=torch.int32,device="cuda")
        self.k.call("project",6,1,1,src,camera,uv,6)
        self.k.call("depth",2,1,1,uv,indices,z,6,2,5)
        self.k.call("atlas_coords",2,1,1,uv,indices,z,tex,coords,6,2,5)
        self.assertEqual(int((z!=0).sum()),15)
        np.testing.assert_allclose(coords[1,2].cpu().numpy(),[.5,.25])
        self.assertEqual(coords[4,4,0].item(),-1)

    def test_crossing_and_clear_subsets(self):
        pose=np.array([[0,0,0],[3,0,0],[0,3,0],[1,1,-1],[1,1,1],[1.5,1.1,1]])
        xyz=gpu(np.stack([pose,pose]))
        xyz[1,3:,2]+=5
        faces=gpu([[0,1,2],[3,4,5]],torch.int32)
        found=detect(self.k,xyz,faces)
        self.assertEqual(len(found),1)
        self.assertEqual(found[0,0].item(),0)
        contact=Contact(SimpleNamespace(k=self.k,faces=faces))
        contact.refresh(xyz)
        xyz.requires_grad_(True)
        score=contact.loss(xyz)
        score.backward()
        self.assertGreater(float(score.detach()),0)
        self.assertLess(float(contact.loss(xyz.detach()-.01*xyz.grad)),float(score.detach()))
        self.assertEqual(float(xyz.grad[1].abs().sum()),0)


if __name__=="__main__":
    unittest.main()