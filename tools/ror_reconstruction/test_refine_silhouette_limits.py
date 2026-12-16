"""Cross-check rigid proofs, large triangles, rounded texture updates and frame labels."""
import os
import unittest
from types import SimpleNamespace
import numpy as np
from PIL import Image
import torch

from refine_contact import detect
from refine_contours import Kernels,gpu
from refine_silhouette_basis import largest,separating_margin,FixedHull
from refine_silhouette_integer import integer_fit
from refine_silhouette_review import bounds,classify


class MotionTests(unittest.TestCase):
    def test_components(self):
        faces=np.array([[1,2,3],[2,3,4],[0,5,6]])
        np.testing.assert_array_equal(largest(7,faces),[0,1,1,1,1,0,0])

    def test_separation_in_and_out_of_plane(self):
        x=np.array([[[0.,0.,0.],[1,0,0],[0,1,0]]])
        for y in [x+[.6,.6,0.],x+[0.,0.,.01]]:
            self.assertGreater(float(separating_margin(x,y)[0]),0.)
        for y in [x,x+[1.,0.,0.],x+.1*np.array([1.,1.,0.])]:
            self.assertLessEqual(float(separating_margin(x,y)[0]),0.)

    def test_only_fixed_hull_pairs_qualify(self):
        tri=np.array([[0.,0.,0.],[1,0,0],[0,1,0]])
        mesh=SimpleNamespace(vertices=np.vstack((tri,tri+[.6,.6,0.],tri)),faces=np.arange(9).reshape(3,3))
        sk=SimpleNamespace(names=["Hull","Sail.01"],ids=np.zeros((9,4),int),weights=np.eye(9,4)*0.)
        sk.weights[:,0]=1.
        sk.ids[6:,0]=1
        check=FixedHull(mesh,sk,np.arange(9)>5)
        keep,proof=check.check(np.array([[0,0,1],[3,1,0],[2,1,2]]))
        np.testing.assert_array_equal(keep,[False,False,True])
        self.assertEqual((proof["triangle_pairs"],proof["times"]),(1,2))
        with self.assertRaises(ValueError):FixedHull(mesh,sk,np.ones(9,bool))
        sk.ids[:]=0
        with self.assertRaises(ValueError):FixedHull(mesh,sk,np.zeros(9,bool)).check(np.array([[0,0,2]]))

    def test_error_classes_and_crop(self):
        def im(xs):
            a=np.zeros((100,100,4),np.uint8)
            a[50,40:40+len(xs),3]=np.array(xs)*255
            return Image.fromarray(a)
        label=classify(im([1,1,0,1,1,0]),im([1,0,1,1,0,1]),im([1,1,0,0,0,1]))
        np.testing.assert_array_equal(label[50,40:46],[1,2,2,3,4,4])
        box,_,detail,_=bounds(label[None])
        self.assertEqual(box,(40,50,46,51))
        self.assertTrue(detail[0]<=41<detail[2])

    def test_integer_budget_and_protection(self):
        gen=np.random.default_rng(39)
        start=gen.integers(10,240,(11,11,3),dtype=np.uint8)
        mask=gen.random((11,11))>.3
        uv=gen.random((1100,2),dtype=np.float32)
        target=gen.integers(0,255,(len(uv),3)).astype(np.float32)
        src=torch.tensor(np.column_stack((uv,target)))
        final=integer_fit(start,src,mask,start,1)
        np.testing.assert_array_equal(final[~mask],start[~mask])
        self.assertEqual(abs(final.astype(int)-start).max(),1)
        def error(tex):
            x,y=(uv*10).T
            i,j=x.astype(int),y.astype(int)
            u,v=(x-i)[:,None],(y-j)[:,None]
            p=tex[j,i]*(1-u)*(1-v)+tex[j,i+1]*u*(1-v)+tex[j+1,i]*(1-u)*v+tex[j+1,i+1]*u*v
            return abs(np.floor(p+.5)-target).sum()
        self.assertLess(error(final),error(start))

    @unittest.skipUnless(os.name=="nt" and torch.cuda.is_available(),"Requires Windows CUDA runtime")
    def test_long_triangle_pair_and_small_cells(self):
        k=Kernels()
        for scale in (1.,300.):
            a=np.array([[-1,-1,0],[1,-1,0],[0,1,0]])*scale
            b=np.array([[0,0,-1],[0,.1,1],[.1,0,1]])
            f=gpu(np.arange(6).reshape(2,3),torch.int32)
            x=np.vstack((a,b))
            y=np.vstack((a,b+[0.,0.,10.]))
            hits=detect(k,gpu(np.stack((x,y))),f)
            self.assertEqual(len(hits),1)
            self.assertEqual(hits[0,0].item(),0)
            self.assertEqual(set(hits[0,1:].tolist()),{0,1})


if __name__=="__main__":
    unittest.main()