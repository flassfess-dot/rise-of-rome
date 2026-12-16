"""The two articulated stays remain independent from the coachwork."""
from types import SimpleNamespace
import unittest

import numpy as np
from refine_stays import SEATS,PROFILE,binding,build,link,tone


class StayTests(unittest.TestCase):
    def test_closed_pair_with_common_arc_and_moving_feet(self):
        parts=[]
        for s,seat in zip((-1,1),SEATS,strict=True):
            part,amount=link(np.array(seat),s)
            self.assertTrue(part.is_volume and part.body_count==1)
            self.assertEqual(len(part.faces),216)
            self.assertEqual(len(part.vertices),len(amount))
            self.assertEqual(np.count_nonzero(amount==1.),13)
            self.assertEqual(np.count_nonzero(amount==0.),13)
            ring=part.vertices[:-2].reshape(-1,12,3)
            positions=ring.mean(1)
            np.testing.assert_allclose(positions[[0,-1]],part.vertices[-2:])
            np.testing.assert_allclose(positions[1:]*[s,1.,1.],np.asarray(PROFILE)[:,:3])
            self.assertTrue(np.all(np.diff(amount[:-2].reshape(-1,12)[:,0])<0))
            parts.append(positions)
        np.testing.assert_allclose(parts[0][1:],parts[1][1:]*[-1.,1.,1.])
        self.assertNotEqual(parts[0][0,2],parts[1][0,2])

    def test_exact_anchor_and_frame_weights(self):
        rig=SimpleNamespace(names=["a","b","c","d","Detail.Frame"],
                            ids=np.array([[0,1,2,3]]),weights=np.array([[.15,.59,.21,.05]]))
        ids,w=binding(rig,0,np.array([1.,.75,.25,0.]))
        np.testing.assert_allclose(w.sum(1),1.)
        np.testing.assert_array_equal(ids[0],[1,2,0,3])
        np.testing.assert_allclose(w[0],[.59,.21,.15,.05])
        np.testing.assert_allclose(w[1:,0],[.25,.75,1.])
        np.testing.assert_array_equal(ids[1:,0],4)
        np.testing.assert_array_equal(rig.ids,[[0,1,2,3]])

    def test_blanket_blue_cannot_bleed_onto_stays(self):
        obs=np.array([[[30,42,237],[210,160,79],[7,10,26]]],np.uint8)
        out=tone(obs,np.full((1,3),87.))
        self.assertEqual(out.dtype,np.uint8)
        self.assertTrue((out[:,:,0]>out[:,:,1]).all() and (out[:,:,1]>out[:,:,2]).all())
        self.assertGreater(out[0,1].mean(),out[0,0].mean())

    def test_reuse_requires_distinct_checked_painted_editions(self):
        from refine_cart_overview import overview
        for version,archer,painted,previous in [
                ("new","rig",False,"old"),("new",None,True,"old"),("new","rig",True,"new")]:
            with self.assertRaises(ValueError):overview("base",version,archer,painted,previous)

    def test_cannot_attach_twice_or_to_a_different_carriage(self):
        for tags in (["Horse","Frame"],["Horse","Hitch","Rail","Frame","Brace"]):
            with self.assertRaises(ValueError):build(None,None,None,None,np.asarray(tags))
        with self.assertRaises(ValueError):link(np.zeros(3),0)


if __name__=="__main__":
    unittest.main()