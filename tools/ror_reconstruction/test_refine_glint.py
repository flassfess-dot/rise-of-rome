import unittest
from types import SimpleNamespace
import numpy as np

from refine_glint import DEVELOPMENT,TEST,TRAIN,evaluate,light,shade,unit


class GlintTests(unittest.TestCase):
    params=np.array([.0,.0,1.,.1,10.,2.,2.,.4,.15,.06])

    def test_reference_never_enters_shader(self):
        pix=np.zeros((1,2,12),np.uint8)
        pix[:,:,0:4]=[30,60,90,201]
        pix[0,0,4:]=[255,255,128,128,128,128,255,255]
        result=shade(pix,self.params,np.array([0.,0.,1.]))
        np.testing.assert_array_equal(result[:,:,3],201)
        np.testing.assert_array_equal(result[0,1],pix[0,1,:4])
        self.assertGreater(result[0,0,0],pix[0,0,0])
        with self.assertRaises(ValueError):
            shade(np.zeros((1,1,16)),self.params,np.ones(3))
        pix[0,0,11]=0
        with self.assertRaises(ValueError):
            shade(pix,self.params,np.ones(3))

    def test_light_tracks_spoke_axis(self):
        tangent=unit(np.array([[1.,0.,0.],[-1.,0.,0.],[0.,0.,1.]]))
        normal=np.tile([0.,0.,1.],(3,1))
        rgb=np.full((3,3),64.)
        out=light(rgb,self.params,tangent,normal,normal)
        np.testing.assert_allclose(out[0],out[1])
        self.assertGreater(out[0,0],out[2,0])
        np.testing.assert_allclose(light(rgb,self.params,tangent,normal,-normal),rgb)

    def test_independent_angles(self):
        self.assertTrue(set(TRAIN)<=set(DEVELOPMENT))
        self.assertFalse(set(DEVELOPMENT)&set(TEST))
        orbit=SimpleNamespace(basis=lambda d,angle:np.eye(3))
        with self.assertRaises(ValueError):
            evaluate(SimpleNamespace(orbit=orbit),np.zeros((1,1,1,16)),np.array([[DEVELOPMENT[-1],1]]),self.params)