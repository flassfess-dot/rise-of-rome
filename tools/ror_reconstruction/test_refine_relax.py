import unittest

import numpy as np
import trimesh

from refine_relax import alternate,retriangulate,turn_uv


class RelaxTests(unittest.TestCase):
    def setUp(self):
        self.uv=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
        self.faces=np.array([[2,0,1],[0,2,3]])
        self.swaps=[[self.faces.tolist(),[[2,3,1],[0,1,3]]]]

    def test_winding_and_uv_seams(self):
        np.testing.assert_array_equal(alternate(self.faces),self.swaps[0][1])
        actual=turn_uv(self.faces,self.uv,np.arange(4),self.swaps)
        np.testing.assert_array_equal(actual,self.swaps[0][1])
        weld=np.array([0,1,2,3,0])
        with self.assertRaises(ValueError):
            turn_uv(np.array([[2,0,1],[4,2,3]]),self.uv[weld],weld,self.swaps)
        folded=self.uv.copy()
        folded[2]=[.2,.2]
        with self.assertRaises(ValueError):turn_uv(self.faces,folded,np.arange(4),self.swaps)

    def test_mapping_reordered_split_vertices(self):
        weld=np.array([3,1,0,2])
        rows=np.roll(self.faces[::-1],1,axis=1)
        raw=np.argsort(weld)[rows]
        result=turn_uv(raw,self.uv[weld],weld,self.swaps)
        np.testing.assert_array_equal(weld[result],self.swaps[0][1][::-1])

    def test_bad_edge_and_overlapping_edit(self):
        for other in [[2,0,3],[2,1,0],[1,3,4],[0,0,3]]:
            with self.assertRaises(ValueError):alternate([self.faces[0],other])
        m=trimesh.creation.box()
        a,b=next((i,j) for i,j in m.face_adjacency if np.allclose(m.face_normals[i],m.face_normals[j]))
        out,edits=retriangulate(m,[(a,b)])
        self.assertTrue(out.is_volume)
        self.assertEqual(len(edits),1)
        self.assertEqual(m.euler_number,out.euler_number)
        np.testing.assert_array_equal(m.vertices,out.vertices)
        self.assertAlmostEqual(m.volume,out.volume)
        for bad in [[(a,b),(b,a)],[(-1,0)],[(0,len(m.faces))]]:
            with self.assertRaises(ValueError):retriangulate(m,bad)


if __name__=="__main__":unittest.main()