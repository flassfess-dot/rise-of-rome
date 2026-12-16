"""Regressions for the fixed corner posts and their fitted trim."""
import unittest

import numpy as np
from refine_posts import reshape,layout,SEATS


def fixture():
    parts=[]
    tags=[]
    for side in (-1,1):
        for front in (False,True):
            y=25. if front else 71.
            angles=np.arange(20)*np.pi/10.
            ring=np.column_stack([side*(49.+4.*np.cos(angles)),y+5.*np.sin(angles),np.zeros(20)])
            parts.append(np.vstack([ring+[0.,0.,h] for h in np.linspace(53.,136.,9)]))
            tags.extend(["Upright"]*180)
            length=62 if front else 38
            for j in (0,1):
                parts.append(np.tile([side*47.,y+4.*j,137.],(length,1)))
                tags.extend(["Trim"]*length)
    return np.vstack([*parts,[0.,41.,90.],[51.,0.,22.]]),np.asarray(tags+["Driver","Body"])


class PostTests(unittest.TestCase):
    def test_symmetric_sections_and_static_cabin(self):
        v,tags=fixture()
        copy=v.copy()
        q=reshape(v,tags)
        np.testing.assert_array_equal(v,copy)
        np.testing.assert_array_equal(q[-2:],v[-2:])
        p=q[tags=="Upright"].reshape(2,2,9,20,3)
        np.testing.assert_allclose(p[0],p[1]*[-1.,1.,1.])
        self.assertTrue(np.all(np.diff(p[:,:,:,:,2],axis=2)>0.))
        self.assertTrue(np.all(np.any(q[tags=="Upright"]!=v[tags=="Upright"],axis=1)))

    def test_lower_rings_fall_off_and_ends_preserved(self):
        v,tags=fixture()
        q=reshape(v,tags)
        shifts=[]
        for _,_,_,trims,n in layout(v,tags):
            for ix in trims:
                np.testing.assert_array_equal(q[ix,:2],v[ix,:2])
                dz=q[ix,2]-v[ix,2]
                rings=dz[:-2].reshape(-1,n)
                np.testing.assert_allclose(rings[0],dz[-2])
                np.testing.assert_allclose(rings[1],dz[-2]*.65)
                np.testing.assert_array_equal(rings[-1],0.)
                self.assertEqual(dz[-1],0.)
                shifts.append(dz[-2])
        np.testing.assert_allclose(shifts,SEATS)

    def test_mislabelled_parts_are_rejected(self):
        v,tags=fixture()
        with self.assertRaises(ValueError):reshape(v, np.where(tags=="Trim","Driver",tags))
        with self.assertRaises(ValueError):reshape(v*[-1.,1.,1.],tags)
        v[np.flatnonzero(tags=="Trim")[0],1]=25.
        with self.assertRaises(ValueError):reshape(v,tags)

    def test_rear_bevel_is_kept_but_an_unrelated_mesh_is_rejected(self):
        v,tags=fixture()
        v[21,2]+=.0913
        self.assertAlmostEqual(np.ptp(reshape(v,tags)[20:40,2]),.0913)
        v[21,2]+=.9
        with self.assertRaises(ValueError):reshape(v,tags)


if __name__=="__main__":
    unittest.main()