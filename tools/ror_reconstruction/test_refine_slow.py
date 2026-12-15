import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from refine_slow import Clip,window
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