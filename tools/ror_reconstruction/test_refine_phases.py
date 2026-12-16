"""Bounds and stream invariants for the phase-based fit."""
import unittest
import numpy as np

from refine_correct import phase_schedule,schedule
from refine_phases import strip


def layout():
    base={"POSITION":0,"NORMAL":1}
    tree=dict(animations=[dict(channels=[dict(target=dict(node=0,path="weights"),sampler=1)],
               samplers=[dict(input=0,output=1),dict(input=0,output=5,interpolation="LINEAR")])],
              nodes=[dict(mesh=0)],skins=[dict(inverseBindMatrices=1)],buffers=[dict(byteLength=28)],
              meshes=[dict(weights=[0.],extras=dict(targetNames=["Correction.00"]),
                     primitives=[dict(attributes=base,indices=2,targets=[dict(POSITION=3,NORMAL=4)])])],
              images=[dict(bufferView=0)],accessors=[dict(bufferView=i+1) for i in range(6)],
              bufferViews=[dict(byteOffset=4*i,byteLength=4) for i in range(7)])
    return tree


class ShapeTimelineTests(unittest.TestCase):
    def test_linear_interpolation_at_start_end_and_every_key(self):
        for n in (30,45,60):
            for steps in (1,16,128):
                basis=phase_schedule(n,n,steps)
                self.assertEqual(basis.shape,(n*steps,n))
                np.testing.assert_array_equal(basis[::steps],np.eye(n))
                np.testing.assert_allclose(basis.sum(1),1.)
                self.assertGreaterEqual(basis.min(),0)
                self.assertAlmostEqual(basis[-1,-1],1./steps)
                self.assertAlmostEqual(basis[-1,0],1.-1./steps)

    def test_equivalent_before_refinement(self):
        rng=np.random.default_rng(98)
        for n in (30,45,60):
            q=rng.normal(size=(24,80))
            np.testing.assert_allclose(phase_schedule(n,n,16)@(schedule(n,24)@q),
                                       schedule(n,24,16)@q,atol=1.e-12)

    def test_invalid_key_grid(self):
        for args in [(30,24,1),(3,3,1),(30,30,0),(61,61,1)]:
            with self.assertRaises(ValueError):phase_schedule(*args)

    def test_only_corrective_tail_removed(self):
        tree=layout()
        data=bytes(range(28))
        self.assertEqual(strip(tree,data),data[:16])
        self.assertEqual(len(tree["accessors"]),3)
        self.assertEqual(len(tree["bufferViews"]),4)
        self.assertEqual(tree["buffers"][0]["byteLength"],16)
        self.assertEqual(len(tree["animations"][0]["samplers"]),1)
        self.assertNotIn("targets",tree["meshes"][0]["primitives"][0])

    def test_reject_reused_animated_accessors(self):
        for change in (lambda x:x["animations"][0]["samplers"][0].update(output=3),
                       lambda x:x["images"][0].update(bufferView=5),
                       lambda x:x["bufferViews"][2].update(byteLength=30),
                       lambda x:x["accessors"][5].update(bufferView=4),
                       lambda x:x["animations"][0]["samplers"][1].update(interpolation="STEP"),
                       lambda x:x["skins"][0].update(inverseBindMatrices=3)):
            tree=layout()
            change(tree)
            with self.assertRaises(ValueError):strip(tree,bytes(range(28)))


if __name__=="__main__":
    unittest.main()