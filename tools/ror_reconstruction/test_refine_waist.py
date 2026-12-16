"""Motion, separation and observation checks without a game install or GPU."""
from types import SimpleNamespace
import unittest
import numpy as np
from refine_waist_sources import UNITS,SIZE,cameras
from refine_waist_joints import support,weights,reach,orient
from refine_waist_motion import scores,HELD
from refine_waist_fit import separate
from refine_waist_cloth import stencil,SASH


class Stance(unittest.TestCase):
    def test_joints(self):
        for name in UNITS:
            for hip,knee,ankle in support(name):
                new=hip+np.array([[0,0,0],[.5,1.1,-.8],[-1.,.2,.3]])
                bend=reach(hip,knee,ankle,new)
                np.testing.assert_allclose(bend[0],knee,atol=1.e-10)
                for vector,result in [(knee-hip,bend-new),(ankle-knee,ankle-bend)]:
                    rot=orient(vector,result)
                    np.testing.assert_allclose(rot@vector,result,atol=1.e-10)
                    np.testing.assert_allclose(np.linalg.det(rot),1.)
                with self.assertRaises(ValueError):reach(hip,knee,ankle,new+100.)

    def test_skin(self):
        for name in UNITS:
            z=np.arange(50,140,.13)
            value=weights(z,name=="chariot_archer")
            self.assertTrue((value>=0).all())
            self.assertLessEqual(np.count_nonzero(value,axis=1).max(),4)
            np.testing.assert_allclose(value.sum(1),1.)
            np.testing.assert_allclose(value[z<59.,0],1.)
            np.testing.assert_allclose(value[z>131.,4],1.)

    def test_weights_disjoint(self):
        sk=SimpleNamespace(names=["Detail.Frame","Driver.Support","other"],
            ids=np.array([[0,2],[1,0]]),weights=np.array([[.9,.1],[1.,0.]]))
        mask=np.array([False,True])
        self.assertEqual(separate(sk,mask)["shared"],0)
        sk.weights[1]=[.99,.01]
        for joint in (0,2):
            sk.ids[1,1]=joint
            with self.assertRaises(ValueError):separate(sk,mask)

    def test_fold(self):
        per=np.ones((2,45,32))
        per[1]*=50
        per[1][:,HELD]=.2
        proof=scores(per,np.arange(32))
        self.assertEqual(proof["count"],8)
        self.assertEqual(proof["improved"],45)
        self.assertAlmostEqual(proof["after"],.2)
        with self.assertRaises(ValueError):scores(per[:,:,:30],np.arange(30))

    def test_crop_registration(self):
        for name in UNITS:
            orb=SimpleNamespace(basis=lambda d,deg:np.eye(3))
            cam,off=cameras(SimpleNamespace(unit=SimpleNamespace(name=name),orbit=orb))
            self.assertEqual(SIZE%4,0)
            self.assertFalse((off%4).any())
            np.testing.assert_allclose(cam[:,:2,3]+off,-.5)

    def test_sash(self):
        for name in UNITS:
            h=SASH[name]
            p=np.array([[0.,32.,h+1],[0.,32.,h],[0.,32.,h-14.]])
            self.assertEqual(stencil(p,name).tolist(),[4,4,3])