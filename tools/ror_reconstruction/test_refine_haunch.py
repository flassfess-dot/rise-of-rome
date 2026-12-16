"""Preserve manifold seams, closed playback, actor ownership and donor UV seams."""
import unittest
import numpy as np
import trimesh

from refine_haunch import rim,join,blend,posterior,fit_rear,attach
from refine_haunch_export import split_uv,hem
from refine_actor_movie import GAIT


class Remount(unittest.TestCase):
    def sections(self):
        def cap(n,y,offset):
            a=np.arange(n)*np.pi*2./n
            p=np.column_stack([22.*np.cos(a),np.full(n,y),95.+34.*np.sin(a)])
            v=np.vstack([p,[0.,y+(8. if offset else -8.),95.]])
            f=np.column_stack([np.arange(n),np.roll(np.arange(n),-1),np.full(n,n)])+offset
            return v,f[:,::-1] if offset else f
        a,fa=cap(13,-74.,0)
        b,fb=cap(21,-65.,len(a))
        return np.vstack([a,b]),fa,fb

    def test_bridge(self):
        v,a,b=self.sections()
        f,uv=join(rim(v,a,True),rim(v,b,False))
        t=np.vstack([a,b,f])
        self.assertEqual(len(f),34)
        self.assertTrue(trimesh.Trimesh(v,t,process=False).is_volume)
        self.assertGreater(np.abs(np.linalg.det(uv[:,1:]-uv[:,:1])).min(),1.e-6)
        ids,tri,chart=split_uv(f,uv)
        self.assertEqual(len(ids),36)
        np.testing.assert_array_equal(ids[tri],f)
        np.testing.assert_allclose(chart[tri],uv,atol=1.e-6)
        with self.assertRaises(ValueError):rim(v,t,True)
        with self.assertRaises(ValueError):rim(v,np.vstack([a,b]),True)

    def test_blending(self):
        v,a,b=self.sections()
        f,_=join(rim(v,a,True),rim(v,b,False))
        t=np.vstack([a,b,f])
        positions=np.stack([v,v+[1.,2.,3.]])
        result,active=blend(positions,t,np.unique(f),steps=2)
        np.testing.assert_allclose(result[1]-result[0],np.tile([1.,2.,3.],(len(v),1)))
        self.assertEqual(len(active),len(v))
        np.testing.assert_array_equal(posterior(v,t,-68.),np.arange(len(v))>=14)

    def test_clearance(self):
        v=np.array([[39.,-45.,86.],[-39.,-45.,86.],[12.,27.,9.],[8.,36.,100.]])
        x=fit_rear(v[None])[0]
        self.assertAlmostEqual(x[0,0],-x[1,0])
        self.assertLess(x[0,0],33.)
        self.assertLess(x[3,1],-6.)
        np.testing.assert_array_equal(x[2],v[2])
        np.testing.assert_array_equal(x[:,2],v[:,2])

    def test_weight_ownership(self):
        from refine_fit import Skin
        p=np.zeros((45,25,3))
        p[1:,:12,1]=35.
        p[1:,12:24,1]=-35.
        p[:,24]=0.
        ids=np.zeros((25,4),int)
        ids[12:24,0]=1
        ids[24,0]=2
        old=Skin(list("abcd"),[],None,None,ids,np.tile([1.,0.,0.,0.],(25,1)),None,None)
        mask=np.array(["Horse"]*24+["Driver"])
        new=attach(old,mask,dict(points=p),p[:,[24,9,13]],np.array([24]))
        np.testing.assert_array_equal(new.ids[:,0],[2,0,1])
        np.testing.assert_array_equal(new.weights[:,0],np.ones(3))

    def test_material_border(self):
        points=np.array([[-22.,-61.5,105.],[22.,-66.5,105.],[0.,-67.,132.]])
        np.testing.assert_allclose(hem(points),0.,atol=1.e-6)
        np.testing.assert_allclose(hem(points+[0.,4.,0.]),4.)
        np.testing.assert_allclose(hem(points-[0.,4.,0.]),-4.)

    def test_film(self):
        self.assertEqual(GAIT[0],(24,"horse"))
        self.assertIn((24,"rear"),GAIT)
        self.assertEqual(len(set(GAIT)),len(GAIT))
        for d in (0,16,20,24,28):
            for case in ("horse","stride"):self.assertIn((d,case),GAIT)