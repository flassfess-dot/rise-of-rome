"""Audit the four rotating closed components in addition to the sprite alpha."""
from copy import deepcopy
import unittest

import numpy as np
import trimesh

from refine_drums import assemble,disc,rolling_profile,HUBS,cuts
from refine_drum_audit import Drums
from refine_fit import Skin
from refine_review import valid_drums
from refine_rolling_audit import count_openings


def rigid(n):
    w=np.zeros((n,4))
    w[:,0]=1.
    return Skin(["Root"],[-1],np.zeros((1,3)),np.array([[2.,0.,0.]]),np.zeros((n,4),int),w,
                np.tile(np.eye(3),(30,1,1,1)),np.zeros((30,1,3)))


class SolidWheelTests(unittest.TestCase):
    def test_detect_stationary_and_opposite_rotation(self):
        pattern=np.random.default_rng(16).normal(size=(3,360))
        data=np.array([[np.roll(pattern,p*rate,axis=1) for p in range(30)] for rate in [12,-12,0,9]])
        stats=rolling_profile(data)
        self.assertEqual(stats["speed"],[12,-12,0,9])
        self.assertEqual(stats["turns"],[1.,-1.,0.,.75])
        self.assertLess(max(stats["noise"]),.00001)

    def test_caps_preserve_independent_components_and_weights(self):
        parts=[trimesh.creation.box(extents=[40.,14.,14.]).apply_translation(hub) for hub in HUBS]
        mesh=trimesh.util.concatenate(parts+[trimesh.creation.box()])
        body,rig,loops=cuts(mesh,rigid(len(mesh.vertices)))
        self.assertTrue(body.is_volume)
        self.assertEqual(body.body_count,5)
        self.assertEqual(len(loops),4)
        np.testing.assert_allclose(rig.weights.sum(1),1.)
        np.testing.assert_allclose(abs(body.vertices[:,0]).max(),70.23)
        with self.assertRaises(ValueError):cuts(mesh,rigid(len(mesh.vertices)),130.)

    def test_wheels_are_closed_rigid_and_independent(self):
        body=trimesh.creation.box()
        rig=rigid(len(body.vertices))
        model,skin=assemble(body,rig,20,detail=False)
        self.assertEqual(model.body_count,5)
        self.assertTrue(model.is_volume)
        self.assertEqual(len(rig.names),1)
        self.assertEqual(len(skin.names),5)
        for side in (-1,1):
            wheel=disc(side,np.radians(240),detail=True)
            self.assertTrue(wheel.is_volume)
            self.assertEqual(count_openings(wheel.faces),0)
            self.assertGreater(wheel.area_faces.min(),.00001)
        xyz=skin.points(model.vertices)
        audit=Drums.__new__(Drums)
        audit.scale=1.
        audit.indices=[np.flatnonzero(skin.ids[:,0]==j) for j in range(1,5)]
        audit.frames=[]
        audit.dist=[]
        audit.openings=[0]*4
        for positions in [*xyz,xyz[0]]:audit.sample(positions)
        check=audit.result()
        self.assertEqual(check["frames"],31)
        self.assertLess(check["rigid_error_px"],.0001)
        for entry in check["rotation"]:
            self.assertAlmostEqual(entry["turns"],1.,places=6)
            self.assertGreater(entry["axis"][0],.9999)
            self.assertLess(entry["max_step_error_deg"],.0001)

    def test_gate_requires_decoded_pattern_and_physical_rotation(self):
        old=dict(glb="old")
        source=dict(turns=[1.]*4,speed=[12]*4)
        metrics=dict(source=source,before=dict(mae=[16.]*4,glb="old"),
                    after=dict(speed=[12]*4,mae=[11.]*4,glb="new"))
        checks=dict(frames=481,openings=[0]*4,rigid_error_px=.0001,
              rotation=[dict(axis=[1.,0.,0.],turns=1.,max_step_error_deg=.001) for _ in range(4)])
        child=dict(glb="new",topology=dict(rest_crossing_pairs=0),peak_pairs=0,samples=120,
                  dense=dict(glb="new",drums=checks,substeps=16,peak=0),drums=dict(source=source),disc_match=metrics)
        self.assertTrue(valid_drums(old,child))
        for keys,v in [(("dense","drums","rotation",0,"axis",0),-1.),
                         (("disc_match","after","mae",2),16.),(("disc_match","after","speed",0),0),
                         (("disc_match","before","glb"),"unrelated"),(("dense","peak"),1),
                         (("dense","drums","frames"),480),(("dense","drums","rigid_error_px"),.002)]:
            row=deepcopy(child)
            part=row
            for key in keys[:-1]:part=part[key]
            part[keys[-1]]=v
            self.assertFalse(valid_drums(old,row))


if __name__=="__main__":
    unittest.main()