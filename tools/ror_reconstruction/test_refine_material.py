import unittest

import numpy as np

from refine_material import colours,material_map


class MaterialTests(unittest.TestCase):
    def test_components(self):
        for estimated in (False,True):
            rgb=material_map(256,estimated)
            np.testing.assert_array_equal(rgb[192,65],[255,230,0])
            self.assertAlmostEqual(float(rgb[192,65,1])*.9/230.,.9)
            self.assertGreater(rgb[64,228,2],rgb[64,60,2])
            self.assertLess(rgb[64,228,1],rgb[64,60,1])
            self.assertGreater(rgb[64,60,2],200)

    def test_fitted_rim_preserves_spokes_and_body(self):
        before=material_map(256,True)
        after=material_map(256,True,True)
        np.testing.assert_array_equal(before[:,:215],after[:,:215])
        np.testing.assert_array_equal(before[128:],after[128:])
        self.assertGreater(after[64,240,1],before[64,240,1])
        self.assertLess(after[64,240,2],before[64,240,2])

    def test_control_views(self):
        from refine_material_review import control_views
        pairs=control_views()
        self.assertEqual(len(pairs),26)
        self.assertEqual({d for d,p in pairs},set(range(32))-{0,2,16,18,3,14})
        self.assertEqual(len({p for d,p in pairs}),26)
        self.assertTrue(all(0<=p<45 for d,p in pairs))

    def test_heldout_and_team_colours_excluded(self):
        pal=np.array([[178,126,60,255],[149,149,141,255],[253,250,231,255]])
        values=np.repeat(np.array([[0,0,100,178,126,60],[16,8,232,149,149,141],
            [2,0,101,0,33,255],[14,2,100,253,250,231],[0,9,230,253,250,231]]),510,0)
        np.testing.assert_allclose(colours(values,pal),pal[:2,:3])
        with self.assertRaises(ValueError):colours(values[:510],pal)


if __name__=="__main__":unittest.main()