"""Regression cases for fitted harness horses and the registered donor gait."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from refine_passenger_export import limited_colour,team_changes,restore_coat
from refine_passenger_fit import reach
from refine_steed_anchor import groups
from refine_steed_tracks import distances,ground
from refine_steed_guard import near_triangles
from refine_steed_profile import rows
from rig_gltf import TO_GLTF


class SteedTests(unittest.TestCase):
    def test_support_uses_the_lowest_pose_for_each_vertex(self):
        a=SimpleNamespace(orig=torch.zeros((3,4,3)))
        a.orig[:,:,2]=torch.tensor([[2.,18.,4.,100.],[55.,7.,6.,101.],[54.,8.,9.,102.]])
        s=reach(a,SimpleNamespace(unit=SimpleNamespace(name="chariot")))
        self.assertEqual(s[0],0.)
        self.assertEqual(s[2],0.)
        self.assertEqual(s[3],1.)
        self.assertTrue(0.<s[1]<.29)

    def test_horizontal_foot_slip_is_visible_even_at_the_same_height(self):
        v=np.zeros((4,2,3))
        v[:,1,2]=6.
        u=v.copy()
        u[0,1,1]=1.
        self.assertEqual(ground(v,u)["support_shift"],0.)
        u[1,0,1]=.003
        with self.assertRaises(ValueError):ground(v,u)

    def test_independent_hindlimbs_and_dominant_weights(self):
        roles=["Hoof.HL","Pastern.HL","Lower.HL","Hoof.HR","Pastern.HR","Lower.HR","Root"]
        sk=SimpleNamespace(ids=np.column_stack([np.full(7,6),np.arange(7)]),
                           weights=np.tile([.1,.9],(7,1)),names=roles)
        names,take,g=groups(sk,7)
        self.assertEqual(names,roles[:6])
        self.assertFalse(take[-1])
        q=np.zeros((2,7,3))
        r=q.copy()
        r[0,1,0]=4.
        r[1,4,2]=3.
        r[:,6,1]=8.
        d=distances(q,r,g)
        self.assertEqual(d.sum(),7.)
        self.assertEqual(d[0,1],4.)
        self.assertEqual(d[1,4],3.)
        with self.assertRaises(ValueError):groups(sk,6)

    def test_avoid_projection_on_occluded_tail(self):
        xyz=np.array([[0.,-4.,70.],[0.,-150.,120.],[26.,-60.,93.]])
        old=np.full((3,3),45,np.uint8)
        updated=limited_colour(old,old+60,xyz)
        np.testing.assert_array_equal(updated[0],old[0])
        self.assertLess(updated[2,0],updated[1,0])

    def test_two_mesh_streams_reuse_the_same_clock(self):
        v=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
        raw=[np.array([1.,1.]),v@TO_GLTF.T,(v+5.)@TO_GLTF.T,np.arange(3),np.zeros_like(v)]
        def primitive(i):return dict(attributes=dict(POSITION=i,NORMAL=4),indices=3,
                                    targets=[dict(POSITION=4+i,NORMAL=6+i)])
        meshes=[dict(primitives=[primitive(i)]) for i in [1,2]]
        ch=dict(sampler=0,target=dict(path="weights"))
        tree=dict(animations=[dict(channels=[ch,ch],samplers=[dict(output=0)])],meshes=meshes)
        ids=np.arange(6)
        tri=ids.reshape(2,3)
        delta=np.zeros((1,6,3))
        delta[0,4,1]=.4
        pack=dict(weights=np.ones((1,1)),scale=1.,base=np.vstack([v,v+5.]),shape=delta)
        with patch("refine_passenger_export.accessor",lambda t,b,i:raw[i]):
            changes=team_changes(tree,None,pack,ids,tri)
            self.assertEqual(set(changes),{5,6,7,8})
            np.testing.assert_allclose(changes[6]@TO_GLTF,delta[0,3:])
            raw[0][-1]=0.
            with self.assertRaises(ValueError):team_changes(tree,None,pack,ids,tri)

    def test_profile_window_follows_the_reference_hotspot(self):
        from PIL import Image
        im=Image.new("RGBA",(1,10),(0,0,0,255))
        seq=SimpleNamespace(images=[(im,0,5)],index=np.zeros((32,45),int),orbit=SimpleNamespace(anchor=(8.5,8.5)))
        a=SimpleNamespace(v=torch.zeros((3,3)),s=16,cams=torch.zeros((32,3,4)))
        a.cams[:,1,3]=8.5
        a.cams[16,1,3]=6.5
        with patch("refine_steed_profile.gpu",side_effect=lambda x,t:torch.as_tensor(x,dtype=t)):
            mask=rows(a,seq)
        self.assertEqual(mask.shape,(45,32,16,1))
        self.assertEqual(mask[0,0].sum(),6)
        self.assertEqual(mask[44,16].sum(),8)

    def test_protect_an_almost_coplanar_pair(self):
        face=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],np.float32)
        verts=np.vstack([face,face+[0.,0.,.00005],face+[0.,0.,.05]])[None]
        f=np.arange(9).reshape(3,3)
        hits=torch.tensor([[0,0,1],[0,0,2]])
        with patch("refine_steed_guard.gpu",side_effect=lambda x,*args:x), \
             patch("refine_steed_guard.detect",return_value=hits):
            bad=near_triangles(None,verts,f,.001)
        np.testing.assert_array_equal(bad,[[0,0,1]])

    def test_restore_detail_without_colour_overflow(self):
        xyz=np.array([[0.,-4.,70.],[0.,-150.,120.],[26.,-60.,93.],[26.,-60.,30.]])
        old=np.full((4,3),245,np.uint8)
        updated=restore_coat(old,np.zeros_like(old),xyz)
        self.assertTrue((updated[0]>updated[2]).all())
        self.assertTrue((updated[2]>updated[1]).all())
        self.assertTrue((updated[3]>=206).all())