"""Motion, topology, texture ownership and source registration of the two plume tips."""
from types import SimpleNamespace
import unittest

import numpy as np
import trimesh

from refine_steed_join import clearance,comp,strip,rebind,speed
from refine_steed_export import layout
from refine_steed_markings import flank


class PlumeTests(unittest.TestCase):
    def setUp(self):
        self.x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,-1.],
                         [0.,0.,1.],[1.,0.,1.],[0.,1.,1.],[0.,0.,2.]])
        self.end=np.array([[0,1,2],[4,6,5]])
        self.shell=np.array([[0,3,1],[1,3,2],[2,3,0],[4,5,7],[5,6,7],[6,4,7]])
        self.tags=np.full(8,"Horse")
        self.patch=strip(self.end[:1],self.end[1:],0,0)[0]

    def test_strip_closes_both_holes_with_consistent_winding(self):
        self.assertEqual(len(comp(self.tags,np.vstack([self.shell,self.end]))[1]),4)
        for twist in range(3):
            for pattern in range(8):
                patch=strip(self.end[:1],self.end[1:],twist,pattern)[0]
                f=np.vstack([self.shell,patch])
                mesh=trimesh.Trimesh(self.x,f,process=False)
                self.assertEqual(len(comp(self.tags,f)[1]),0)
                self.assertTrue(mesh.is_watertight and mesh.is_winding_consistent)
                self.assertEqual(mesh.euler_number,2)

    def test_intersection_visible_in_the_second_sample(self):
        x=np.vstack([self.x,[[.5,.1,-.2],[.5,.1,.2],[.5,.25,.2]]])
        other=np.array([[8,9,10]])
        clear=x.copy()
        clear[8:,2]+=4.
        self.assertGreater(clearance(clear[None],self.end[:1],other),0.)
        self.assertEqual(clearance(np.stack([clear,x]),self.end[:1],other),0.)

    def test_rebind_recovers_pose_with_a_rotating_basis(self):
        sk=SimpleNamespace(world=np.tile(np.eye(3),(4,2,1,1)),ids=np.arange(2)[:,None],weights=np.ones((2,1)))
        sk.world[2,0]=[[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]
        pack=dict(points=np.zeros((4,2,3)),base=np.zeros((2,3)),shape=np.zeros((4,2,3)),weights=np.eye(4))
        pack["points"][:,0,0]=np.arange(4)
        target=pack["points"][:,:1]+[.4,1.3,1.]
        error=rebind(pack,sk,np.array([1]),0,target,True)
        self.assertLess(error,.000001)
        self.assertEqual(sk.ids[1,0],0)
        np.testing.assert_allclose(pack["points"][:,1],target[:,0])
        local=pack["base"][1]+pack["shape"][:,1]
        world=np.einsum("tij,tj->ti",sk.world[:,0],local)+pack["points"][:,0]
        np.testing.assert_allclose(world,target[:,0])

    def test_wrap_belongs_to_the_speed_bound(self):
        x=np.zeros((5,1,3))
        x[:,0,2]=np.arange(5)
        self.assertEqual(speed(x,[0]),dict(speed=4.,acceleration=5.))

    def test_new_faces_have_private_coordinates(self):
        old=np.vstack([self.shell,self.end])
        new=np.vstack([self.shell,self.patch])
        uv=np.arange(16).reshape(8,2)/500.+.12
        source=np.zeros((160,160,3),np.uint8)
        source[10:30,10:30,2]=156
        actor=(np.arange(8),old,uv,source)
        info=dict(removed=[6,7],tip=[4,5,6,7],donor=None,bridge=self.patch.tolist())
        ids,tri,coords,tex=layout(actor,self.tags,new,old,info)
        np.testing.assert_array_equal(ids[tri],new)
        np.testing.assert_allclose(coords[tri[:6]],uv[self.shell])
        np.testing.assert_array_equal(tex[10:30,10:30],source[10:30,10:30])
        self.assertEqual(len(np.unique(tri[-6:])),18)
        self.assertTrue(np.all(coords>=0.) and np.all(coords<=1.))

    def test_cavalry_markings_exclude_tail_cloth_and_leg(self):
        samples=np.array([[28.,60.,108.],[-28.,60.,108.],[0.,63.,105.],
                          [28.,32.,108.],[29.,62.,76.],[11.,89.,110.]])
        np.testing.assert_array_equal(flank(samples),[1.,1.,0.,0.,0.,0.])

    def test_complete_comparison_cannot_hide_a_mismatched_import(self):
        from refine_steed_release import sequence
        old=np.zeros((32,45,2,3))
        old[:,:,0,:2]=.87
        old[:,:,1,:2]=.94
        step=np.repeat(old[:,:,1:2],2,axis=2)
        step[1,2,1,0]=.93
        table,total=sequence(old,step)
        self.assertEqual(total["worse"],0)
        np.testing.assert_array_equal(table[1,2,:,0],[.87,.94,.93])
        step[1,2,0,0]=.92
        with self.assertRaises(ValueError):sequence(old,step)