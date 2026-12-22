import unittest
import numpy as np
import trimesh

from refine_carried import item_faces
from refine_orchard import placement,fruit,settle
from refine_harvest import split_item
from types import SimpleNamespace


class HarvestTests(unittest.TestCase):
    def test_uv_duplicates_weld_to_one_volume(self):
        v,idx,tri,uv=fruit(3,np.zeros(3),5.29)
        m=trimesh.Trimesh(v,idx[tri],process=False)
        self.assertTrue(m.is_volume and m.is_winding_consistent)
        self.assertEqual(m.euler_number,2)
        self.assertEqual(len(v),222)
        self.assertTrue((uv[:,0]>1024).all() and (uv[:,0]<1152).all())
        self.assertTrue((uv[:,1]>384).all() and (uv[:,1]<512).all())
        self.assertLessEqual(np.linalg.norm(v,axis=1).max(),5.290001)

    def test_peaks_are_matched_one_to_one(self):
        peaks=np.array([[5.75,-7.75,67],[-6.75,-6.25,61],[-6.25,5.25,48],[1.25,10.75,45]])
        np.testing.assert_allclose(placement(peaks),placement(peaks[::-1]))
        with self.assertRaises(ValueError):placement(peaks[:3])
        with self.assertRaises(ValueError):placement(np.repeat(peaks[:1],4,axis=0))

    def test_basket_floor_and_neighbour_clearance(self):
        example=trimesh.creation.box(extents=[46.,46.,5.])
        example.apply_translation([0,0,-21.])
        xy=np.array([[-6.,-6.],[6.,-6.],[-6.,6.],[6.,6.]])
        xyz,gap=settle(example.vertices,example.faces,xy)
        self.assertTrue((gap>=.085).all() and (gap<.086).all())
        self.assertTrue((xyz[:,2]<-12.).all())
        with self.assertRaises(ValueError):settle(example.vertices,example.faces,xy*.5)

    def test_body_basket_and_separate_load(self):
        faces=np.array([[0,1,2],[2,3,4],[5,6,7],[6,7,8],[9,10,11],[12,13,14]])
        np.testing.assert_array_equal(item_faces(faces,4,[3,3]),[False,False,True,True,True,True])
        with self.assertRaises(ValueError):item_faces(faces,4,[3,4])
        faces[4,0]=6
        with self.assertRaises(ValueError):item_faces(faces,4,[3,3])

    def test_rigid_split_rejects_mixed_faces(self):
        sk=SimpleNamespace(names=["Body","Basket.Shell"],ids=np.ones((2603,4),int))
        sk.ids[[0,2,4],0]=0
        ids,faces,tri=split_item(sk,np.array([[0,2,4],[1,3,5]]))
        np.testing.assert_array_equal(ids[tri],[[1,3,5]])
        with self.assertRaises(ValueError):split_item(sk,np.array([[0,1,2]]))