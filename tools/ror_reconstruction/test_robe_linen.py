import unittest

import numpy as np
import torch

from refine_robe_linen import interpolate,measure,quality,seams
from refine_robe_publish import check_texture


class LinenTests(unittest.TestCase):
    def test_patch_wraps_horizontally_but_not_across_hem(self):
        field=torch.zeros(5,8,3)
        field[0,0]=1.
        out=interpolate(field,50,80,True)
        np.testing.assert_allclose(out[0,-1],out[0,1],atol=2.e-6)
        np.testing.assert_allclose(out[-1],0.,atol=1.e-6)
        self.assertAlmostEqual(float(out[0,0,0]),1.,places=5)
        plain=interpolate(field,50,80,False)
        self.assertEqual(float(plain[0,-1,0]),0.)

    def test_match_duplicate_edges_by_geometry(self):
        f=np.array([[0,1,2],[4,3,1],[4,2,3],[1,3,2]])
        split=np.array([0,1,2,3,0])
        coords=np.array([[.12,.18],[.22,.21],[.29,.19],[.11,.1],[.89,.26]])
        pairs=seams(split,f,coords)
        self.assertEqual(len(pairs),2)
        np.testing.assert_array_equal(split[pairs[:,0]],split[pairs[:,1]])
        coords[4]=coords[0]
        self.assertEqual(len(seams(split,f,coords)),0)

    def test_motion_ignores_breaks_and_source_changes(self):
        tex=torch.full((2048,2048,3),100.)
        tex[200,1300]=140.
        xy=torch.tensor([[10,10],[1200,200],[1300,200],[1200,210],[1200,240]])/2047
        truth=torch.full((5,3),100.)
        truth[3]=165.
        links=torch.tensor([[0,0],[4,2],[1,3],[2,-1],[-1,1]])
        stats=measure(tex,torch.cat([xy,truth],1),links)
        self.assertEqual(stats["robe"]["pairs"],3)
        self.assertEqual(stats["robe"]["stationary"],2)
        self.assertAlmostEqual(stats["robe"]["still"],20.,places=3)
        self.assertAlmostEqual(stats["robe"]["jumps"],.5)
        self.assertEqual(stats["body"]["pairs"],1)

    def test_low_rgb_error_cannot_override_flicker_or_bad_seams(self):
        old=dict(roughness=12.,robe=dict(still=13.,jumps=.30),all=dict(motion_error=19.))
        ok=dict(roughness=.45,robe=dict(still=4.,jumps=.06),all=dict(motion_error=14.))
        transitions={"ankle":[20.,1.],"waist":[7.,1.5]}
        quality(ok,transitions)
        check_texture(old,ok)
        with self.assertRaises(ValueError):quality(old,transitions)
        with self.assertRaises(ValueError):quality(ok,dict(transitions,ankle=[4.,5.]))
        with self.assertRaises(ValueError):quality(ok,dict(ankle=[4.,1.]))
        with self.assertRaises(ValueError):quality(dict(ok,roughness=float("nan")),transitions)
        bad=dict(ok,robe=dict(still=9.,jumps=.14,mae=0.))
        with self.assertRaises(ValueError):quality(bad,transitions)
        with self.assertRaises(ValueError):check_texture(old,bad)


if __name__=="__main__":
    unittest.main()