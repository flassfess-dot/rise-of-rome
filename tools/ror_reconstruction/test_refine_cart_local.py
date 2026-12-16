"""Frame-wise scoring must preserve the weak views and all movable objects."""
import unittest

import numpy as np

from refine_cart_local import merit,modes


class LocalCartTests(unittest.TestCase):
    def test_equal_average_prefers_no_lost_frames(self):
        base=np.full((32,45),.92)
        ref=np.full_like(base,.91)
        offset=np.zeros((4,3))
        good=np.ones_like(base)*.13
        bad=good.copy()
        bad[16]-=.4
        bad[8]+=.4
        self.assertAlmostEqual(good.mean(),bad.mean())
        self.assertGreater(merit(base,ref,good,offset),merit(base,ref,bad,offset))

    def test_nonuniform_motion_inside_one_view(self):
        base=np.full((32,45),.95)
        ref=base-.001
        offset=np.zeros((3,3))
        good=np.ones_like(base)*.15
        bad=good.copy()
        bad[16,11]-=.4
        bad[16,14]+=.4
        np.testing.assert_allclose(good.mean(1),bad.mean(1))
        self.assertGreater(merit(base,ref,good,offset),merit(base,ref,bad,offset))

    def test_mirrored_frame_and_untouched_neighbours(self):
        v=np.array([[42,40,90],[-42,40,90],[25,32,104],[0,20,91],
                    [31,23,48],[31,23,48],[-31,23,48]],float)
        roles=np.array(["Body","Body","Driver","Horse","Frame","Frame","Frame"])
        directions,labels=modes(v,roles,np.zeros_like(v),2)
        self.assertEqual(len(labels),len(set(labels)))
        self.assertTrue(any(label.startswith("support") for label in labels))
        for a,b in [(0,1),(5,6)]:
            np.testing.assert_allclose(directions[:,a]*[-1,1,1],directions[:,b])
        self.assertFalse(directions[:,2:5].any())


if __name__=="__main__":
    unittest.main()