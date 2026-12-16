"""Parametric changes to an assembly should not move the figure or unseat a socket."""
import unittest

import numpy as np
from refine_joinery import HITCH,BRACKET,INNER,section,check_metric,sections
from refine_panels import timber
from refine_woodwork import path


class JoineryTests(unittest.TestCase):
    def test_symmetric_hitch_stations_and_frozen_ends(self):
        points=[[35.,i*6.,42.+i] for i in range(len(HITCH))]
        base=path(points,2.7).vertices
        copy=base.copy()
        mirror=[-1.,1.,1.]
        left=section(base*mirror,HITCH,12,-1)
        right=section(base,HITCH,12)
        np.testing.assert_array_equal(base,copy)
        np.testing.assert_allclose(left,right*mirror)
        np.testing.assert_array_equal(right[:12],base[:12])
        np.testing.assert_array_equal(right[-14:],base[-14:])
        self.assertTrue(np.all(np.any(right[12:-14]!=base[12:-14],axis=1)))

    def test_rail_seats(self):
        base=path([[31.,15.,42.+i*17.] for i in range(4)],1.9).vertices
        out=section(base,BRACKET,12)
        np.testing.assert_array_equal(out[:12],base[:12])
        np.testing.assert_array_equal(out[-14:],base[-14:])
        self.assertGreater(np.linalg.norm(out-base,axis=1).max(),8.)

    def test_beam_sections_stay_planar(self):
        base=timber([[i*8.,29.,4.,39.,54.] for i in range(len(INNER))],1).vertices
        out=section(base,INNER,8,timber=True)
        ring=out[:-2].reshape(-1,8,3)
        np.testing.assert_allclose(np.ptp(ring[:,:,1],axis=1),0.)
        np.testing.assert_allclose(ring[[0,-1]].mean(1),out[-2:])
        np.testing.assert_array_equal(base[-10:-2],out[-10:-2])

    def test_refuse_wrong_member_or_unsupported_cart(self):
        with self.assertRaises(ValueError):section(np.zeros((120,3)),HITCH,12)
        with self.assertRaises(ValueError):sections(np.ones((500,3)),np.full(500,"Driver"))

    def test_inversion_and_strain_are_rejected(self):
        v=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.]])
        f=np.array([[0,1,2]])
        self.assertEqual(check_metric(v,v,f)["area_min"],1.)
        with self.assertRaises(ValueError):check_metric(v,v[::-1],f)
        with self.assertRaises(ValueError):check_metric(v,4.*v,f)


if __name__=="__main__":
    unittest.main()