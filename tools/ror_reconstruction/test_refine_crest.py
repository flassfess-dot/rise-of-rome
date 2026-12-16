"""Preserve the painted box footprint, symmetry, wall thickness and all eight mounting seats."""
import unittest
import numpy as np

from refine_crest import profile,reshape
from refine_posts import layout
from refine_woodwork import CARTS,shell
from test_refine_posts import fixture


class UpperEdgeTests(unittest.TestCase):
    def setUp(self):
        self.wall=shell(CARTS["chariot_archer"]).vertices.copy().reshape(71,16,3)

    def test_symmetric_top_only(self):
        original=self.wall.copy()
        q=profile(self.wall)
        np.testing.assert_array_equal(original,self.wall)
        np.testing.assert_array_equal(q[:,:4],self.wall[:,:4])
        np.testing.assert_array_equal(q[:,12:],self.wall[:,12:])
        np.testing.assert_allclose(q,q[::-1]*[-1.,1.,1.],atol=1.e-6)
        self.assertTrue((q[:,4:12]!=self.wall[:,4:12]).any())
        self.assertGreater(np.linalg.norm(q[:,4:8]-q[:,11:7:-1],axis=2).min(),1.)

    def test_refuse_different_or_collapsed_wall(self):
        with self.assertRaises(ValueError):profile(self.wall[1:])
        self.wall[2,2,2]+=.4
        with self.assertRaises(ValueError):profile(self.wall)
        with self.assertRaises(ValueError):profile(self.wall*0.)

    def test_eight_seats_never_move(self):
        w,tags=fixture()
        w=np.vstack([w[:-1],self.wall.reshape(-1,3)])
        tags=np.r_[tags[:-1],np.full(self.wall.size//3,"Body")]
        q=reshape(w,tags)
        np.testing.assert_array_equal(w[~np.isin(tags,["Body","Trim"])],q[~np.isin(tags,["Body","Trim"])])
        for _,_,_,trims,n in layout(w,tags):
            for ix in trims:
                np.testing.assert_array_equal(q[ix[:n]],w[ix[:n]])
                np.testing.assert_array_equal(q[ix[-2]],w[ix[-2]])
                self.assertGreater(np.linalg.norm(q[ix[-1]]-w[ix[-1]]),.01)


if __name__=="__main__":
    unittest.main()