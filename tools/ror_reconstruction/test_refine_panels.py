"""Regression checks for the open carriage and the wheel material."""
import unittest

import numpy as np
import trimesh

from refine_coach_paint import wheels
from refine_panels import box,lower,tips
from refine_woodwork import path


class CoachFinishTests(unittest.TestCase):
    def test_lower_timber_pairs(self):
        members=lower()
        self.assertEqual(len(members),4)
        for tag,part in members:
            self.assertEqual(tag,"Frame")
            self.assertTrue(part.is_volume and part.unique_faces().all())
            self.assertGreater(part.area_faces.min(),.01)
            self.assertEqual(part.euler_number,2)
        for a,b in (members[:2],members[2:]):
            np.testing.assert_allclose(a[1].vertices*[-1.,1.,1.],b[1].vertices)
            self.assertAlmostEqual(a[1].volume,b[1].volume)
        self.assertGreater(members[3][1].bounds[0,0],members[1][1].bounds[1,0])

    def test_raised_crown_preserves_lower_edge_and_other_parts(self):
        v=np.array([[0,10,57],[0,10,94],[41,52,98],[42,78,97],[21,52,98]],float)
        model=trimesh.Trimesh(v,[[0,1,2],[0,2,3]],process=False)
        after=box(model,np.array(["Body"]*4+["Driver"]))
        np.testing.assert_array_equal(v,model.vertices)
        np.testing.assert_array_equal(after.vertices[[0,4]],v[[0,4]])
        np.testing.assert_array_equal(after.vertices[:,:2],v[:,:2])
        self.assertLess(after.vertices[2,2],min(after.vertices[1,2],after.vertices[3,2]))

    def test_independent_tip_heights_and_bases(self):
        before=trimesh.util.concatenate([path([[50*s,y,138],[48*s,y+4,146],[46*s,y+10,154]],[2.3,2.9,3.8])
                                        for s in (-1,1) for y in (80,91)])
        after=tips(before,np.full(len(before.vertices),"Trim"))
        np.testing.assert_array_equal(before.faces,after.faces)
        np.testing.assert_allclose(before.vertices[36::38],after.vertices[36::38])
        high=after.vertices[37::38]
        np.testing.assert_allclose(high[:2]*[-1,1,1],high[2:])
        self.assertGreater(high[0,2],high[1,2]+4.)
        self.assertTrue(after.is_volume)

    def test_monotonic_bright_range_and_separate_rim(self):
        rgb=np.repeat(np.arange(256.)[:,None],3,1)
        for r in (3.,35.,42.6,45.):
            mapped=wheels(rgb,np.full(len(rgb),r))
            self.assertTrue((np.diff(mapped,axis=0)>=-1.e-6).all())
            np.testing.assert_array_equal(mapped[0],[0.,0.,0.])
            np.testing.assert_allclose(mapped[-1],[255.,255.,255.])
        metal=wheels(np.tile([120.,90.,60.],(3,1)),np.array([35.,42.65,46.]))
        np.testing.assert_allclose(metal[1],(metal[0]+metal[2])/2.)
        self.assertLess(np.ptp(metal[2]),np.ptp(metal[0]))


if __name__=="__main__":
    unittest.main()