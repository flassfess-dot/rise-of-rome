"""Tests for the stationary material fit and top-of-deck reconstruction."""
import unittest

import numpy as np

from refine_grain import edges,bounded,inverse,deck_tile
from refine_woodwork import deck,CARTS


class GrainTests(unittest.TestCase):
    def test_graph_never_crosses_material_boundaries(self):
        labels=np.array([[0,1,1,0],[0,2,2,3],[2,2,3,3]])
        ids,pairs=edges(labels)
        self.assertEqual(len(pairs),6)
        np.testing.assert_array_equal(ids[labels==0],np.count_nonzero(labels))
        np.testing.assert_array_equal(ids[labels!=0],np.arange(9))
        flat=labels[labels!=0]
        np.testing.assert_array_equal(flat[pairs[:,0]],flat[pairs[:,1]])
        self.assertTrue(np.all(pairs[:,0]<pairs[:,1]))
        self.assertEqual(len(set(map(tuple,pairs))),len(pairs))

    def test_locked_areas_and_limited_tint(self):
        initial=np.full((1,5,3),100,np.uint8)
        target=np.full_like(initial,[40,55,205])
        result=bounded(initial,target,np.arange(5)[None,:],72.)
        np.testing.assert_array_equal(result[0,:2],initial[0,:2])
        self.assertGreater(result[0,2,2],result[0,3,2])
        self.assertTrue((result[0,2:,0]>=54).all())
        np.testing.assert_array_equal(initial,100)

    def test_registered_points_and_charts_that_miss_the_top(self):
        for name,c in CARTS.items():
            shape=deck(c)
            xyz=shape.vertices
            uv=xyz[:,:2]@np.array([[.4,-1.],[.82,.9]])+[125.,75.]
            inside=np.array([[0.,c.shoulder],[-5.,c.end-5.]])
            loc=np.vstack([inside@np.array([[.4,-1.],[.82,.9]])+[125.,75.],[-21.,-80.]])
            points=inverse(uv,shape.faces,xyz,c,loc)
            np.testing.assert_allclose(points[:-1],inside,atol=1.e-6)
            self.assertTrue(np.isnan(points[-1]).all())
            with self.assertRaises(ValueError):inverse(uv,shape.faces[:-5],xyz,c,loc)
            with self.assertRaises(ValueError):inverse(uv*0.,shape.faces,xyz,c,loc*0.)

    def test_paint_rejection_and_plank_lines_do_not_depend_on_chart_rotation(self):
        x,y=np.meshgrid(np.linspace(-30.,30.,61),np.linspace(54.,81.,28))
        points=np.column_stack([x.ravel(),y.ravel()])
        colours=np.tile([0.,0.,151.,91.,39.,1.,24.],(len(points),1))
        totals=np.vstack([colours,colours*[1.,1.,0.,.20,6.,1.,1.]])
        coords=np.vstack([points,points])
        tile=np.full((66,66,3),[90,65,21],np.uint8)
        rows,cols=np.where(x<60.)
        first=deck_tile(tile,totals,coords,(rows,cols),points,"chariot")
        second=deck_tile(tile,totals,coords,(cols,rows),points,"chariot")
        np.testing.assert_array_equal(first,second.transpose(1,0,2))
        np.testing.assert_array_equal(first[28:],tile[28:])
        self.assertGreater(first[8,30,0],first[8,40,0]+15)
        self.assertTrue((first[rows,cols,0]>first[rows,cols,2]).all())
        with self.assertRaises(ValueError):
            deck_tile(tile,totals,coords-300.,(rows,cols),points,"chariot")


if __name__=="__main__":
    unittest.main()