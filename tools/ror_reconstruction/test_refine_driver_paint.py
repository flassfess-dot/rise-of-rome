"""Check semantic boundaries, surface-space denoising and the driver-only error report."""
import unittest
import numpy as np

from refine_driver_paint import groups,balance,errors,renew
from refine_lining import transfer


class DriverPaintTests(unittest.TestCase):
    def test_strap_is_not_skin(self):
        points=np.zeros((8,6))
        points[:,2]=np.array([69.,75.,79.,80.,83.,95.,100.,101.])-4.6
        role,h=groups(points,"scythed_chariot")
        np.testing.assert_array_equal(role,[1,2,1,1,2,2,3,3])
        self.assertAlmostEqual(h[2],79.)
        self.assertEqual(groups(points,"chariot")[0][2],2)
        self.assertEqual(groups(points,"chariot_archer")[0][6],3)

    def test_interpolate_positions_and_normals_without_overpainting(self):
        uv=np.array([[1.,1.],[12.,1.],[12.,12.],[1.,12.]])
        field=np.column_stack([uv,np.ones((4,4))])
        mask,params,guard=transfer(15,uv,[[0,1,2],[0,2,3]],field,[True,False])
        self.assertTrue(guard[6,6])
        self.assertTrue(mask[3,9])
        self.assertFalse((mask&guard).any())
        y,x=np.nonzero(mask)
        np.testing.assert_allclose(params[:,:2],np.column_stack([x,y]))
        np.testing.assert_allclose(params[:,2:],1.)

    def test_isolated_materials_and_blue_cast(self):
        inside=np.zeros((16,16),bool)
        inside[1:13,2:14]=True
        margin=np.zeros_like(inside)
        margin[1:13,1]=True
        owners=(np.arange(1,13),np.full(12,2))
        y,x=np.nonzero(inside)
        z=np.select([y<=4,y<=8],[65.,82.],105.)
        pos=np.column_stack([x*.2,y*.2+53.,z,np.ones(len(x)),np.zeros((len(x),2))])
        details=inside,pos,margin,owners
        tile=np.full((16,16,3),185,np.uint8)
        tile[inside]=[122,92,76]
        old=tile.copy()
        rays=np.column_stack([x/15.,y/15.,tile[inside],np.ones(len(x)),np.zeros(len(x))])
        base,weight=renew(tile,details,rays,"chariot_archer")
        fit=base.copy()
        fit[inside]=[8,19,179]
        result=balance(base,fit,details,"chariot_archer",weight)
        np.testing.assert_array_equal(tile,old)
        np.testing.assert_array_equal(result[margin],result[owners])
        np.testing.assert_array_equal(result[~(inside|margin)],tile[~(inside|margin)])
        self.assertTrue((result[inside][:,0]>result[inside][:,2]).all())
        fit[9:13]=255
        other=balance(base,fit,details,"chariot_archer",weight)
        np.testing.assert_array_equal(result[:9],other[:9])

    def test_weighted_colour_errors(self):
        tile=np.zeros((2,2,3),np.uint8)
        codes=np.array([[1,2],[3,3]])
        rays=np.array([[0,0,10,10,10,1,0],[1,0,15,15,15,1,0],[0,1,25,25,25,.5,1],
                       [1,1,40,40,40,1,1]],float)
        report=errors(tile,tile+10,rays,codes)
        self.assertEqual(report["footwear"],[10,0])
        self.assertEqual(report["skin"],[15,5])
        self.assertEqual(report["cloth"],[35,25])
        with self.assertRaises(ValueError):errors(tile,tile,rays[:2],codes)


if __name__=="__main__":
    unittest.main()