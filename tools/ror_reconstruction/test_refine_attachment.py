import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import trimesh

from refine_attachment import component,frozen_groups,envelope,layout,serialized,split_team
from refine_review import valid_attachment,valid_coverage
from refine_spokes import check_surface
from refine_suite import family_flags


class AttachmentTests(unittest.TestCase):
    def test_require_one_object(self):
        with TemporaryDirectory() as folder:
            src=Path(folder)
            with self.assertRaises(ValueError):layout(src)
            (src/"feature.json").touch()
            with self.assertRaises(ValueError):layout(src)
            (src/"detail.json").touch()
            self.assertEqual(layout(src),"feature")
            (src/"basket.json").touch()
            with self.assertRaises(ValueError):layout(src)
            (src/"basket.json").unlink()
            (src/"correction.npz").touch()
            with self.assertRaises(ValueError):layout(src)

    def test_rigid_binding(self):
        index=np.array([[0,1]]*6)
        weights=np.array([[1.,0.]]*3+[[0.,1.]]*3)
        skin=SimpleNamespace(names=["skin","object"],ids=index,weights=weights)
        mesh=SimpleNamespace(faces=np.array([[0,1,2],[3,4,5]]))
        np.testing.assert_array_equal(component(mesh,skin,"object"),[3,4,5])
        weights[3]=[.1,.9]
        with self.assertRaises(ValueError):component(mesh,skin,"object")
        weights[3]=[1.,0.]
        with self.assertRaises(ValueError):component(mesh,skin,"object")

    def test_keep_every_previous_fixed_vertex(self):
        mesh=SimpleNamespace(faces=np.array([[0,1,2],[3,4,5]]),vertices=np.zeros((6,3)))
        skin=SimpleNamespace(names=["skin","object"],ids=np.array([[0,1]]*6),
                             weights=np.array([[1.,0.]]*3+[[0.,1.]]*3))
        item=dict(joints=["object"],counts=[3],rigid=3,locked=3)
        shape=np.zeros((2,6,3))
        shape[1,:2]=.04
        rigid,locked=frozen_groups(mesh,skin,shape,item)
        np.testing.assert_array_equal(rigid,[3,4,5])
        np.testing.assert_array_equal(locked,[2,3,4,5])
        for bad in (dict(locked=5),dict(counts=[2]),dict(rigid=2),dict(joints=["skin"])):
            with self.assertRaises(ValueError):frozen_groups(mesh,skin,shape,dict(item,**bad))
        shape[0,4,2]=1.e-7
        with self.assertRaises(ValueError):frozen_groups(mesh,skin,shape,item)

    def test_dynamic_proximity(self):
        points=np.zeros((4,4,3))
        points[:,:3,0]=[2.,4.,8.]
        points[3,3,0]=4.
        np.testing.assert_array_equal(envelope(points,np.array([3]),1.8),[1])

    def test_serialized_source(self):
        scale=.011
        vertices=np.array([[39.51713,-22.9953,33.69078],[37.0814,-21.4103,32.8703]])
        rest=(vertices*scale).astype(np.float32)
        saved=serialized(vertices,rest[::-1],scale)
        np.testing.assert_array_equal((saved*scale).astype(np.float32),rest)
        with self.assertRaises(ValueError):serialized(vertices+.25,rest,scale)
        with self.assertRaises(ValueError):serialized(vertices,rest[:1],scale)

    def test_appended_horse_vertices(self):
        boxes=[trimesh.creation.box().apply_translation([i,0,0]) for i in (-4.,4.,0.)]
        mesh=trimesh.util.concatenate(boxes)
        v,f=trimesh.remesh.subdivide(mesh.vertices,mesh.faces)
        mesh=trimesh.Trimesh(v,f,process=False)
        team=split_team(mesh,[8,8])
        self.assertEqual(len(team),3)
        np.testing.assert_allclose([m.centroid[0] for m in team],[-4.,4.,0.],atol=1.e-10)
        self.assertEqual([len(x.vertices) for x in team],[26,26,26])
        with self.assertRaises(ValueError):split_team(mesh,[7,9])

    def test_require_matching_component_track(self):
        item=dict(kind="feature",joints=["Detail.01"],counts=[614],rigid=614,locked=896,frames=45,
                  errors_px=[.00001,.00001],maximum_px=0.,source="a",output="b")
        attached=dict(parent=dict(hash="a"),attachment=item)
        state=dict(max_pairs=[0]*3,pairs=[[0]*3]*180,rigid_error_px=.0002,
                   cap_distances_px=[[.2,.3]]*180,cap_gap_px=.3)
        row=dict(samples=180,feature=state,corrective=attached,glb="b",detail=dict(radius=.59),
                 topology=dict(vertices_after_weld=35949,component_vertices=[35335,614]))
        self.assertTrue(valid_attachment(row))
        fit=dict(fixed=896,source="a",output="b",samples=5760,views=32,period=45,
                 steps=248,cap=.235,maximum_px=.18,local=0,times=[])
        def check(**extra):
            return valid_coverage(dict(row,corrective=dict(attached,coverage=dict(fit,**extra))))
        line=dict(gained=1,lost=[],added=0,removed=2)
        self.assertTrue(check(line=line))
        self.assertFalse(check())
        self.assertFalse(check(line=dict(line,lost=[[1,4,14,25]])))
        self.assertFalse(check(line=line,fixed=888))
        for bad in (dict(source="b"),dict(output="a"),dict(maximum_px=.01),dict(counts=[15]),
                    dict(rigid=613),dict(locked=613),dict(errors_px=[.09,.001]),dict(frames=1)):
            self.assertFalse(valid_attachment(dict(row,corrective=dict(attached,attachment=dict(item,**bad)))))
        for bad in (dict(cap_distances_px=[]),dict(cap_gap_px=1.1),dict(pairs=[[0,1,0]]*180)):
            self.assertFalse(valid_attachment(dict(row,feature=dict(state,**bad))))
        row["carried"]=dict(body_basket_pairs=[[0,0,0]]*180,palm_min_px=[.5]*180,grip_worst_px=.5,
                            max_pairs=[0]*3,rigid_error_px=.0001)
        item.update(kind="basket",joints=["Basket.Shell"])
        self.assertTrue(valid_attachment(row))
        replay=dict(check=[48,64],source=[8],blender=[[48,0],[64,0]])
        self.assertTrue(check(times=[8],local=217,rigid_check=replay))
        self.assertFalse(check(times=[8],local=217,rigid_check=dict(replay,blender=[[48,0]])))
        self.assertFalse(check(times=[8],local=217,rigid_check=dict(replay,check=[48],blender=[[48,0]])))
        self.assertFalse(check(times=[8],local=217,rigid_check=dict(replay,blender=[[48,0],[64,1]])))
        item["serialized"]=dict(pairs=1,remaining=0,rounding_px=.000004)
        self.assertTrue(valid_attachment(row))
        item["serialized"]["remaining"]=1
        self.assertFalse(valid_attachment(row))
        del item["serialized"]
        row["carried"]["palm_min_px"][-1]=1.01
        self.assertFalse(valid_attachment(row))
        wheels=copy.deepcopy(row)
        wheels["corrective"]["attachment"].update(kind="axle",joints=["Wheel.R","Wheel.L"],counts=[307,307])
        wheels.update(wheels=dict(source=dict(spokes=8)),rolling=dict(rigid_error_px=.00001,openings=[8,8],
            max_pairs=[0]*7,pairs=[[0]*7]*180,axis_dot=1.,rotation=[dict(turns=1.,max_step_error_deg=.001)]*2))
        self.assertTrue(valid_attachment(wheels))
        trial=copy.deepcopy(wheels)
        trial["corrective"]["coverage"]=fit
        self.assertTrue(valid_coverage(trial))
        trial["rolling"]["axis_dot"]=.8
        self.assertFalse(valid_coverage(trial))
        section=dict(spokes=8,gain=.14,depth=.15,adjusted=310,maximum_px=.51,edge_min=.85,
                     edge_max=1.02,area_min=.49,mae=.06,prior_mae=.07,coverage=[.215,.216],
                     goal=[.214,.214],prior_coverage=[.25,.25])
        wheels["wheels"].update(profile_mae_after=.06,refined=dict(coverage=[.215,.216]))
        wheels["wheels"]["source"]["coverage"]=[.214,.214]
        hoop=copy.deepcopy(wheels)
        hoop["corrective"]["attachment"]["rim"]=dict(
            fixed=[100,100],adjusted=414,maximum_px=.5,shift=[.3,-.4],fade=16,
            edge_min=.78,edge_max=1.22,area_min=.84,body_error_px=.000001,
            body_vertices=35335,mae=.06,prior=.07,coverage=[.215,.216])
        self.assertTrue(valid_attachment(hoop))
        for bad in (dict(fixed=[0,5]),dict(adjusted=300),dict(shift=[.5,.9]),
                    dict(body_error_px=.002),dict(body_vertices=35336),dict(prior=.05)):
            changed=copy.deepcopy(hoop)
            changed["corrective"]["attachment"]["rim"].update(bad)
            self.assertFalse(valid_attachment(changed))
        wheels["corrective"]["attachment"]["section"]=section
        self.assertTrue(valid_attachment(wheels))
        for bad in (dict(area_min=-.1),dict(prior_coverage=[.214,.25]),dict(prior_mae=.059),
                    dict(adjusted=615),dict(goal=[0.,0.]),dict(maximum_px=2.)):
            changed=copy.deepcopy(wheels)
            changed["corrective"]["attachment"]["section"].update(bad)
            self.assertFalse(valid_attachment(changed))
        wheels["rolling"]["openings"]=[8,7]
        self.assertFalse(valid_attachment(wheels))

    def test_family_profiles(self):
        for name,locked in [("bowman",True),("villager_forager_carry",True),("chariot",True),
                           ("villager_miner_carry_stone",False),("villager_lumber_carry",False)]:
            flags=family_flags(name,locked)
            self.assertEqual("--attached" in flags,locked)
            self.assertEqual("--rich" in flags,not locked)
            self.assertIn("--strict",flags)
            self.assertIn("--queue",flags)
            self.assertGreater(float(flags[flags.index("--subdivide")+1]),1.)
        with self.assertRaises(ValueError):family_flags("chariot",False)

    def test_shared_rim_shape(self):
        from refine_rim import offset
        center=np.array([5.,1.,-3.])
        points=np.array([[0.,0.,0.],[2.,7.,0.],[1.,0.,-13.],[-1.,19.,0.],[0.,0.,-47.]])+center
        now=offset(points,center,[.3,.4],12.)
        np.testing.assert_array_equal(points[:2],now[:2])
        np.testing.assert_allclose(now[2]-points[2],[0.,.15,.20])
        np.testing.assert_allclose(now[3:]-points[3:],[[0.,.3,.4]]*2)
        for shift in [[0.,0.],[1.,1.],[1.]]:
            with self.assertRaises(ValueError):offset(points,center,shift,16.)

    def test_surface_shape(self):
        base=trimesh.creation.box()
        narrowed=base.copy().apply_scale([.9,.85,1.])
        data=check_surface(base,narrowed)
        self.assertAlmostEqual(data["edge_min"],.85)
        self.assertAlmostEqual(data["area_min"],.765)
        with self.assertRaises(ValueError):check_surface(base,base.copy().apply_scale([.5,.9,1.]))


if __name__=="__main__":unittest.main()