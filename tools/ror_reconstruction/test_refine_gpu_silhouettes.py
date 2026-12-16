"""Exercise GPU contour selection with actual adjacent triangles and a locked vertex."""
import os
import unittest

import numpy as np
import torch

from refine_contours import Kernels,edge_faces,gpu
from refine_guard_correct import soften
from refine_silhouette_fit import bound,constrain,editable
from refine_silhouette_export import colour_mask


@unittest.skipUnless(os.name=="nt" and torch.cuda.is_available(),"Requires Windows CUDA runtime")
class RasterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k=Kernels()

    def force(self,opposite,reverse=False):
        uv=gpu([[4,5,0],[12,5,0],[7,7,2],[9,opposite,-2]])
        a,b=(1,0) if reverse else (0,1)
        edges=gpu([[a,b,2,3]],torch.int32)
        cam=gpu(np.eye(3,4))
        sdf=torch.ones((16,16),device=uv.device)
        z=torch.zeros_like(sdf,dtype=torch.int32)
        grad=torch.zeros_like(uv)
        self.k.call("contour",1,1,1,uv,edges,cam,z,sdf,grad,4,1,16,1.,0.)
        return grad.cpu().numpy()

    def test_priority_weights_camera_phase_pairs(self):
        points=gpu([[4,5,0],[12,5,0],[7,7,2],[9,10,-2]]).repeat(2,2,1,1)
        edges=gpu([[0,1,2,3]],torch.int32)
        cameras=gpu(np.stack([np.eye(3,4),np.eye(3,4)[[1,0,2]]]))
        sdf=torch.ones((2,2,16,16),device=points.device)
        z=torch.zeros_like(sdf,dtype=torch.int32)
        grad=torch.zeros_like(points[:,0]).contiguous()
        priority=gpu([[0.,2.],[3.,1.]])
        self.k.call("contour_priority",1,2,2,points,edges,cameras,z,sdf,grad,4,1,16,1.,0.,priority)
        np.testing.assert_allclose(grad[:,0].cpu().numpy(),[[-8,0,0],[-4,-12,0]],atol=1.e-5)

    def test_internal_diagonal_and_outer_fold(self):
        for reverse in [False,True]:
            np.testing.assert_array_equal(self.force(3,reverse),0.)
            expected=np.zeros((4,3))
            expected[:2,1]=-4.
            np.testing.assert_allclose(self.force(10,reverse),expected,atol=1.e-5)

    def test_all_edges_checked_and_frozen_vertices_unchanged(self):
        x=gpu([[0,0,0],[1,0,0],[0,1,0],[0,0,1]])
        # This cyclic order leaves vertex 3 in the final column when possible.
        f=np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3]])
        self.assertEqual(len(edge_faces(f)),6)
        for index in range(3):
            faces=gpu(np.roll(f,index,axis=1),torch.int32)
            live=gpu([0,0,0,1],torch.int32)
            q=x.clone()
            q[3,2]=1.4
            delta=torch.zeros_like(q)
            votes=torch.zeros_like(live)
            self.k.call("fit_metric",4,1,1,x,x,q,faces,live,delta,votes,4,4,1,.25,.5,0.)
            np.testing.assert_array_equal(delta[:3].cpu(),0.)
            self.assertLess(float(delta[3,2]),-.149)
            self.assertEqual(int(votes[3]),1)


class FitRegionTests(unittest.TestCase):
    def test_planted_feet_and_static_hardware(self):
        names=np.array(["Horse.L","Horse.R","Driver","Driver","Hubs","Deck","Body","Wheel.L"])
        v=np.zeros((len(names),3))
        v[[3,4],2]=171
        points=np.stack([v,v+1])
        q=np.ones((4,*v.shape))
        selected=editable(v,points,q,names)
        np.testing.assert_array_equal(selected,[1,1,0,1,0,0,0,0])
        q[:,1]=0
        points[1,2]=points[0,2]
        np.testing.assert_array_equal(editable(v,points,q),[1,0,0,1,1,1,1,1])

    def test_contact_budget_is_local_in_space_and_time(self):
        f=torch.tensor([[0,1,2],[3,4,5],[6,7,8]])
        w=torch.tensor([[1.,0.],[.5,.5]])
        r=torch.ones((2,9,1))
        d=torch.zeros((2,9,3))
        d[:,:,2]=.2
        constrain(f,w,torch.tensor([[0,0,2]]),r,d)
        np.testing.assert_allclose(r[0,:,0],np.repeat([.084,1.,.084],3))
        np.testing.assert_array_equal(r[1],1.)
        np.testing.assert_allclose(bound(torch.tensor([[0.,3.,4.]]),.5),[[0.,.3,.4]])

    def test_restore_with_continuous_margin(self):
        f=torch.tensor([[0,1,2],[1,2,3],[2,3,4],[3,4,5],[4,5,6]])
        weights=soften(f,torch.arange(7)==0,3)
        np.testing.assert_allclose(weights,[0.,1/3,1/3,2/3,2/3,1.,1.])

    def test_neighbouring_uv_footprints_are_protected(self):
        points=np.array([[.1,.1],[.6,.1],[.6,.6],[.51,.51],[.52,.51],[.51,.52]])
        faces=np.arange(6).reshape(2,3)
        mask=colour_mask(11,points,faces,np.arange(6)<3)
        self.assertTrue(mask[2,2])
        self.assertFalse(mask[5:7,5:7].any())
        self.assertFalse(mask[10].any())


if __name__=="__main__":
    unittest.main()