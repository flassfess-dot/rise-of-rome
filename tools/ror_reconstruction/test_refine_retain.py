import unittest

import numpy as np

from refine_correct import schedule
from refine_retain import damp,support_face
from refine_thin import detail_region
from refine_review import valid_retention


class RetentionTests(unittest.TestCase):
    def test_retention_report(self):
        lost=dict(lost=[[43,25,42,101]],gained=0,removed=6,added=0)
        kept=dict(lost=[],gained=0,removed=6,added=0)
        info=dict(before=lost,after=kept,solve="prior",vertices=26,hash="a"*64)
        data=dict(retained=info,attachment=dict(kind="feature",locked=1058))
        row=dict(glb="b"*64,corrective=data,samples=180,topology=dict(vertices_after_weld=36682))
        self.assertTrue(valid_retention(row))
        for bad in (dict(before=kept),dict(after=lost),dict(after=dict(lost,gained=20)),dict(vertices=36000),
                    dict(hash="b"*64),dict(before=dict(lost,lost=[[45,1,1,1]])),dict(solve="../another")):
            data["retained"]=dict(info,**bad)
            self.assertFalse(valid_retention(row))

    def test_scoring_region(self):
        image=np.zeros((47,64),bool)
        image[20:35,10:21]=True
        image[26,21:55]=True
        start,end=np.array([[7.,26.],[55.,26.]])
        zone=detail_region(image,start,end)
        self.assertTrue(zone[26,44] and zone[27,44])
        self.assertFalse(zone[25,21] or zone[26,54] or zone[28,44])
        self.assertFalse(detail_region(image,start,end*.5).any())
        np.testing.assert_array_equal(zone,detail_region(image,end,start))

    def test_robust_support(self):
        uv=np.array([[0,0],[4,0],[0,4],[-1,-1],[-1,8],[7,-1]],float)
        faces=np.arange(6).reshape(2,3)
        for f in (faces,faces[:,::-1]):
            np.testing.assert_array_equal(support_face(uv,f,[1.,1.]),f[1])
            with self.assertRaises(ValueError):support_face(uv,f,[8.,9.])
        with self.assertRaises(ValueError):support_face(uv,faces[:1],[0.,0.])

    def test_local_cyclic_taper(self):
        faces=np.array([[0,1,2],[0,1,3],[2,1,3],[1,3,4],[4,5,6],[7,8,9]])
        weights=schedule(45,24)
        shape=np.ones((24,10,3),np.float32)
        new=damp(faces,weights,shape,[(43,faces[0])])
        active=weights[43]>0
        self.assertEqual(active.sum(),4)
        self.assertTrue(active[0] and active[-1])
        np.testing.assert_allclose(new[active,:3],0.)
        np.testing.assert_allclose(new[active,3:5],.42)
        np.testing.assert_allclose(new[active,5:7],.82)
        np.testing.assert_array_equal(new[:,7:],shape[:,7:])
        np.testing.assert_array_equal(new[~active],shape[~active])
        np.testing.assert_array_equal(shape,1.)
        both=[(43,faces[0]),(0,faces[3])]
        np.testing.assert_array_equal(damp(faces,weights,shape,both),damp(faces,weights,shape,both[::-1]))


if __name__=="__main__":unittest.main()