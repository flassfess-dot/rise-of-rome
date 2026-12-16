"""Cross-action landmarks and the eight held directions."""
import unittest
import numpy as np
from refine_action_review import ACTIONS,NAMES
from refine_action_boundaries import marks
from refine_action_frame_trial import acceptable,search


class CrossActionTests(unittest.TestCase):
    def test_preserve_area_after_splitting_seams(self):
        xyz=np.array([[0.,0.,0.],[2.,0.,0.],[0.,2.,0.],[0.,0.,0.]])
        tri=np.array([[3,1,2]])
        shifts=np.array([[0.,0.,0.],[.2,.3,0.],[.5,.5,0.],[2.,2.,0.],[0.,0.,3.]])
        got=acceptable(xyz,tri,[0],shifts)
        np.testing.assert_array_equal(got,[True,True,False,False,False])

    def test_strict_majority_for_odd_clips(self):
        def clip(n):
            pixels=np.zeros((32,n,2),np.uint8)
            pixels[:,:n//2,0]=1
            pixels[:,:(n+1)//2,1]=1
            return pixels
        votes=marks([clip(i) for i in [45,45,45,9]])
        self.assertEqual(votes.shape,(4,32,2))
        self.assertTrue(votes[:,:,1].all())
        self.assertFalse(votes[:,:,0].any())

    def test_held_cameras_do_not_choose_a_move(self):
        xyz=np.array([[3.,6.,0.],[-3.,6.,0.]])
        tracks={NAMES[k]:(None,np.zeros((3,3)),np.repeat(np.eye(3)[None],3,0)) for k in ACTIONS}
        basis=np.repeat(np.eye(3)[None],32,0)
        images={k:np.zeros((32,2,20,20,4),np.uint8) for k in ACTIONS}
        for m in images.values():m[:,:,14,:,3]=255
        data=({"scale":1.},(xyz,None,None,None,tracks),images,basis,np.full((32,2),-10.))
        ref,first=search(data,np.arange(2),1)
        for m in images.values():
            m[2::4,:,:,:,3]=0
            m[2::4,:,16,:,3]=255
        after,second=search(data,np.arange(2),1)
        np.testing.assert_array_equal(ref,after)
        # Both 14.5 and 14.0 are in row 14. Pick the smaller displacement.
        np.testing.assert_array_equal(ref,[1.5,0.])
        self.assertEqual(first["final"][0],[0.,0.])
        self.assertEqual(second["final"][0],[0.,1.])


if __name__=="__main__":
    unittest.main()