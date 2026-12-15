"""Regression tests for the driver's independent mesh and local recovery of spline controls."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from refine_assembly import groups
from refine_cabin_review import clip_section
from refine_recover import protect
from refine_review import valid_standing


class StandingTests(unittest.TestCase):
    def test_only_destructive_controls_in_failed_keys(self):
        w=torch.tensor([[1.,0.],[.5,.5],[0.,1.]])
        tags=torch.tensor([[2,1,1],[0,2,1],[1,1,3]])
        lower=torch.tensor([True,False,True])
        self.assertTrue(torch.equal(protect(w,tags,lower),
                                    torch.tensor([[True,False,False],[False,False,True]])))
        with self.assertRaises(ValueError):protect(w,tags,lower[:2])

    def test_no_bridge_or_isolated_driver_vertex(self):
        v=np.tile(np.array([[0.,0.,57],[0.,2.,150],[0.,1.,210]]),(4,1))
        f=np.arange(12).reshape(4,3)
        edges=np.concatenate([f[:,[0,1]],f[:,[0,2]]])
        mesh=SimpleNamespace(vertices=v,faces=f.copy(),edges_unique=edges)
        labels=np.repeat(np.arange(4),3)
        rig=SimpleNamespace(names=["Base","Occupant","Wheel.R","Wheel.L"],
            ids=labels[:,None],weights=np.ones((len(labels),1)))
        np.testing.assert_array_equal(groups(mesh,rig,labels==1),labels)
        mesh.faces[0,0]=4
        with self.assertRaises(ValueError):groups(mesh,rig,labels==1)
        mesh.faces=f
        with self.assertRaises(ValueError):groups(mesh,rig,(labels==1)|(labels==0))

    def test_section_is_a_view_only(self):
        v=np.array([[0.,0.,1.],[1,0,-1.],[0,1,-1.],[0,0,2.],[1,0,2.],[0,1,2.]])
        f=np.arange(6).reshape(2,3)
        keep=np.array([True,True])
        part=np.array([False,True])
        q,tri,uv=clip_section(v,v[:,:2],f,part,keep,v[:,2])
        self.assertEqual(len(tri),3)
        self.assertTrue(np.all(q[tri[1:],2]<=0.))
        np.testing.assert_array_equal(tri[0],f[1])
        np.testing.assert_allclose(q[:,:2],uv)
        self.assertEqual(v[0,2],1.)

    def test_reject_stale_component_counts_or_contact(self):
        a,b="a"*64,"b"*64
        proof=dict(source=a,output=b,kind="axle",locked=7)
        top=dict(component_vertices=[100,20,12,12],faces=270,vertices_after_weld=144)
        s=dict(source=a,output=b,fixed=7,remap="c"*64,driver=20,components=4,driver_faces=36,
               vertices=144,faces=270,original_faces=200,preserved=190,station=5,sole=4,floor=6,
               samples=5760,contacts=0,views=32,period=45,gap_px=.18)
        def allowed(**kw):
            meta=dict(standing=dict(s,**kw),attachment=proof,parent=dict(hash=a))
            return valid_standing(dict(corrective=meta,name="chariot_archer",samples=180,
                                        glb=b,topology=top,bones=18))
        self.assertTrue(allowed())
        for test in (dict(driver=19),dict(contacts=1),dict(remap="other"),dict(sole=0),
                     dict(components=3),dict(gap_px=-.01),dict(station=28),dict(source=b)):
            self.assertFalse(allowed(**test))