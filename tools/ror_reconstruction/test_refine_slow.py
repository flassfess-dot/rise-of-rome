import unittest
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from refine_slow import Clip,window,detail_crop
from rig_gltf import TO_GLTF


class SlowTests(unittest.TestCase):
    def test_wrap_and_nearest(self):
        frames=window(30,29,2)
        self.assertEqual(len(frames),33)
        self.assertEqual(frames[0],(464,29))
        self.assertEqual(frames[7],(471,29))
        self.assertEqual(frames[8],(472,0))
        self.assertEqual(frames[16],(0,0))
        self.assertEqual(frames[-1],(16,1))
        for args in [(30,30,1),(30,-1,1),(30,2,0),(30,3,31)]:
            with self.assertRaises(ValueError):window(*args)

    def test_feature_in_frame(self):
        track=np.array([[[-97,5,0],[22,14,0]],[[29,-41,0],[75,51,0]]],float)
        camera=SimpleNamespace(basis=lambda d,a:np.eye(3),anchor=[127.5,131.5])
        x,y,u,v=detail_crop(track,camera,30.,19)
        self.assertEqual(u-x,v-y)
        xy=track[:,:,:2]+camera.anchor
        self.assertTrue(((xy-[x,y])>=16).all() and (([u,v]-xy)>=16).all())
        with self.assertRaises(ValueError):detail_crop(np.ones((4,3)),camera,30.,19)

    def test_midpoint_with_morph_and_moving_parent(self):
        sample=Clip.__new__(Clip)
        sample.v=np.array([[1.,0.,0.]])
        sample.shapes=np.array([[[0.,0.,2.]]])
        sample.curve=np.array([[0.],[1.]])
        sample.parents=[-1,0]
        sample.translation=np.array([[[0.,0.,0.],[1.,0.,0.]],[[0.,0.,2.],[1.,0.,0.]]])
        sample.rotation=np.tile(np.eye(3),(2,2,1,1))
        sample.axis=np.array([[[0.,0.,np.pi/2],[0.,0.,0.]]])
        sample.inv=np.tile(np.eye(4),(2,1,1))
        sample.weights=np.array([[1.]])
        sample.ids=np.array([[1]])
        sample.reference=np.array([[[2.,0.,0.]]])
        np.testing.assert_allclose(sample.pose(0),sample.reference[0])
        rot=Rotation.from_euler("z",45.,degrees=True)
        target=(rot.apply([2.,1.,0.])+[0.,0.,1.])@TO_GLTF
        np.testing.assert_allclose(sample.pose(8)[0],target)


if __name__=="__main__":unittest.main()