"""Inner walls retain the same boundary as the occupied box and never tint an outside face."""
import unittest
import numpy as np

from refine_lining import restore,strips,transfer
from refine_woodwork import CARTS,shell


class LiningTests(unittest.TestCase):
    def test_ring_mapping_even_with_a_split_vertex(self):
        for name,c in CARTS.items():
            body=shell(c)
            v=np.asarray(body.vertices)
            f=body.faces.copy()
            xyz=np.vstack([v,v[f[-1,0]]])
            f[-1,0]=len(v)
            coords,inside=strips(v,xyz,f,body)
            self.assertEqual(int(inside.sum()),980 if name=="chariot_archer" else 1680)
            inside_ids=f[inside]
            self.assertTrue((inside_ids[:-1]%(len(v)//71)>=len(v)//142).all())
            np.testing.assert_array_equal(coords.min(0),[0.,0.])
            np.testing.assert_array_equal(coords.max(0),[70.,1.])
            broken=f.copy()
            broken[3,1]=broken[3,0]
            with self.assertRaises(ValueError):strips(v,xyz,broken,body)

    def test_bilinear_footprint_protected_at_uv_join(self):
        uv=np.array([[0.,0.],[8.,0.],[0.,8.],[4.2,0.],[4.2,8.],[7.9,0.]])
        param=uv/8.
        faces=np.arange(6).reshape(2,3)
        mask,points,guard=transfer(9,uv,faces,param,[True,False])
        self.assertTrue(guard[1,4])
        self.assertFalse(mask[1,4])
        self.assertTrue(mask[1,3])
        self.assertFalse((mask&guard).any())
        np.testing.assert_allclose(points,np.column_stack(np.where(mask)[::-1])/8.)
        with self.assertRaises(ValueError):transfer(9,uv,faces,param,[False,False])
        with self.assertRaises(ValueError):transfer(9,uv*0.,faces,param,[True,False])

    def test_band_continues_through_a_light_patch(self):
        s,z=np.meshgrid(np.linspace(0.,70.,141),np.linspace(0.,1.,45))
        points=np.column_stack([s.ravel(),z.ravel()])
        colors=np.full((len(points),3),[12,14,95],np.uint8)
        colors[points[:,1]>.5]=[75,54,30]
        patch=(abs(points[:,0]-33.)<3.)&(abs(points[:,1]-.31)<.09)
        colors[patch]=[240,235,194]
        painted=restore(colors,points,"chariot_archer")
        self.assertLess(np.max(painted[patch,0]),22)
        self.assertGreater(np.min(painted[patch,2]),72)
        self.assertTrue(np.all(painted[points[:,1]==0.]==colors[points[:,1]==0.]))
        with self.assertRaises(ValueError):restore(colors,points,"unknown")
        with self.assertRaises(ValueError):restore(colors,points+1.,"chariot_archer")


if __name__=="__main__":
    unittest.main()