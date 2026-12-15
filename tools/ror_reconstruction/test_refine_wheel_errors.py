from types import SimpleNamespace
import unittest

import numpy as np

from refine_wheel_errors import errors,region


class WheelErrors(unittest.TestCase):
    def test_occluded_body_and_bound(self):
        # Both wheels and the body may project into the same extra pixel.
        a=np.array([1,0,1,0,1,1,0],bool)
        b=np.array([1,1,0,1,0,1,0],bool)
        body=np.array([0,0,0,1,0,1,0],bool)
        zone=np.array([1,1,1,1,0,0,0],bool)
        masks,row=errors(a,b,body,zone)
        np.testing.assert_array_equal(np.sum(masks,axis=0),a!=b)
        self.assertEqual([row[k] for k in ("wheel","near","body","far")],[1,1,1,1])
        self.assertAlmostEqual(row["iou"],2/6)
        self.assertAlmostEqual(row["bound"],3/5)
        best=0.
        for value in range(16):
            replace=body.copy()
            replace[zone]|=(value&(1<<np.arange(4)))>0
            best=max(best,(a&replace).sum()/(a|replace).sum())
        self.assertEqual(best,row["bound"])
        with self.assertRaises(ValueError):errors(a,b,body,~zone)
        with self.assertRaises(ValueError):errors(a,body,b,zone)

    def test_disjoint_envelopes(self):
        xyz=np.array([[0,0,0],[1,0,0],[0,2,0],[21,0,0],[23,0,0],[20,3,0]],float)
        poses=np.stack((xyz,xyz+[0.,2.,0.]))
        cfg=SimpleNamespace(canvas_size=40,meters_per_pixel=1.,anchor=(6.,8.))
        mask=region(poses,[np.arange(3),np.arange(3,6)],np.eye(3),cfg)
        self.assertTrue(mask[5,3] and mask[15,9] and mask[10,26] and mask[16,26])
        self.assertFalse(mask[8,14] or mask[4,6] or mask[18,28])


if __name__=="__main__":unittest.main()