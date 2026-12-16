"""Guard the continuous window, independent actor ownership and rear leg motion."""
import unittest
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import trimesh

from refine_actor_glb import owner,closure
from refine_actor_bundle import seating
from refine_actor_sway import span,offsets
from refine_actor_page import controls
from refine_coach_archer import opening,rail,terminal
from refine_coach_bent import curve
from refine_coach_measure import measure
from refine_coach_uv import rims,tube,extension
from refine_shaft_yoke import collar
from refine_waist_sources import UNITS
from refine_woodwork import shell,CARTS


class Actors(unittest.TestCase):
    def test_partition(self):
        for label in ("Wooden floor","Shafts","Hitch","Handrail","Supports","Painted box"):
            self.assertEqual(owner(label),"chariot")
        self.assertEqual(owner("Driver"),"archer")
        self.assertEqual(owner("Horse"),"horse")

    def test_parent_closure(self):
        nodes=[dict(children=[1,4]),{},dict(children=[0]),{},dict(children=[5]),{}]
        # Joint ids need not agree with the order of scene nodes.
        joints=[2,0,1,4,5]
        self.assertEqual(closure(nodes,joints,{4}),[0,1,3,4])
        self.assertEqual(closure(nodes,joints,{0,2}),[0,1,2])

    def test_window(self):
        body=shell(replace(CARTS[UNITS[0]],high=137.,low=111.))
        v,f=body.vertices,body.faces
        labels=np.full(len(v),"Body")
        uv=v[:,:2]*.001+.5
        for profile in ("wide","oval","old"):
            p=opening(v,f,labels,profile)
            model=trimesh.Trimesh(p.v,p.f,process=False)
            self.assertTrue(model.is_volume)
            self.assertEqual(model.euler_number,-2 if profile=="old" else 0)
            np.testing.assert_array_equal(v,p.v[:len(v)])
            values=extension(p,v,f,f,uv)
            np.testing.assert_allclose(values,p.v[p.shell,:2]*.001+.5,atol=1.e-7)
            uv_rim=rims(p)
            self.assertLess(float(np.max(uv_rim[:,:,0])),216.)
            self.assertLess(float(np.max(uv_rim[:,:,1])),96.)
            a,b,c=np.moveaxis(uv_rim,1,0)
            self.assertGreater(float(np.abs(np.linalg.det(np.stack([b-a,c-a],axis=1))).min()),.001)
        with self.assertRaises(ValueError):opening(v,f,labels,"unknown")

    def test_timber(self):
        for side in (-1,1):
            segment=rail(side,36.65)
            end=terminal(side)
            for m in (segment,end):
                self.assertTrue(m.is_volume)
                u=tube(m.faces,len(m.vertices))
                self.assertTrue(np.all((u>=0.)&(u<=1.)))
                self.assertLess(np.ptp(u[:,:,0],axis=1).max(),.09)
            np.testing.assert_allclose(segment.vertices[-2:,0],36.65*side)

    def test_fall(self):
        points=[[u,round(87.+.18*u)+a,round(46.+.034*u)+s+b,32]
                for u in range(129,201) for a in range(-4,5) for b in range(-4,5)
                for s in (-37,37) if a*a+b*b<=12]
        sections=measure(UNITS[0],np.array(points))
        self.assertEqual(len(sections),35)
        np.testing.assert_allclose([r["width"] for r in sections],74.)
        trace=curve(sections)
        self.assertTrue((np.diff(trace[:,1])<0.).all())
        with self.assertRaises(ValueError):measure(UNITS[0],np.array(points[:10]))

    def test_collar(self):
        v=np.tile([[-30.,-118.,116.],[28.,-118.,116.],[28.,-118.,116.],[28.,-118.,116.]],(45,1,1))
        tag=np.array(["Horse","Horse","Shaft","Driver"])
        q=collar(v,tag)
        self.assertGreater(q[0,1,0],v[0,1,0])
        self.assertLess(q[0,0,0],v[0,0,0])
        np.testing.assert_array_equal(q[:,2:],v[:,2:])
        np.testing.assert_array_equal(q[:,:,1:],v[:,:,1:])

    def test_sway(self):
        fg=np.ones((45,160,160),bool)
        fg[:20,60:78,42:54]=False
        fg[20:,60:78,101:110]=False
        fg[:,:,35:38]=False
        track=span(fg)
        self.assertEqual(track[4,66,0],53.5)
        self.assertEqual(track[4,66,1],109.5)
        self.assertEqual(track[30,66,1],100.5)
        same=span(np.ones_like(fg))
        points=np.tile([[26.,-17.,84.],[-26.,-17.,84.]],(45,1,1))
        cam=np.array([[-1.,0.,0.,75.5],[0.,.5,-.866,151.5],[0.,.866,.5,0.]])
        shifts=offsets(points,cam,track,same,np.ones(2,bool))
        self.assertLess(shifts[10,0],-3.)
        self.assertGreater(shifts[30,1],3.)
        # A periodic filter must treat the seam identically to any other cut.
        shifted=offsets(points,cam,np.roll(track,11,axis=0),same,np.ones(2,bool))
        np.testing.assert_allclose(shifted,np.roll(shifts,11,axis=0),atol=1.e-10)
        self.assertLess(float(np.abs(shifts[0]-shifts[-1]).max()),
                        float(np.abs(track[0]-track[-1]).max()))

    def test_floor(self):
        sel=np.repeat(["Horse","Deck","Body"],3)
        f=np.arange(9).reshape(3,3)
        uv=np.tile([[.02,.04],[.08,.04],[.08,.10]],(3,1))+np.repeat([0.,.3,.65],3)[:,None]
        empty=np.full((64,64,3),[56,37,11],np.uint8)
        tex=np.full_like(empty,[245,182,117])
        mask=seating(sel,f,uv,empty,tex)
        np.testing.assert_array_equal(mask[4,4],empty[4,4])
        np.testing.assert_array_equal(mask[23,23],tex[23,23])
        np.testing.assert_array_equal(mask[45,45],empty[45,45])

    def test_view(self):
        orb=SimpleNamespace(basis=lambda d,deg:np.eye(3),anchor=(319.5,319.5))
        views=controls(SimpleNamespace(orbit=orb,unit=SimpleNamespace(name=UNITS[0])))
        self.assertEqual(len(views),32)
        np.testing.assert_allclose(np.add(views[24]["lo"],views[24]["offset"]),orb.anchor)