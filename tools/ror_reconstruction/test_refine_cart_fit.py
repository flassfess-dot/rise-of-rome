"""Regression checks for a shared cart shape, partial occlusions and atlas cleanup."""
import unittest
import numpy as np
import torch
import trimesh

from refine_cart_views import count_pixels,compact
from refine_cart_fit import basis,feasible,fitted_body,separating_planes
from refine_wood_color import observed_finish,support_map,surface_finish


class CartFitTests(unittest.TestCase):
    def test_occlusion_counts_match_direct_composition(self):
        rng=np.random.default_rng(42)
        shape=(45,4,10,9)
        fixed,source=[rng.random(shape)<.47 for _ in range(2)]
        fixed[:,:,:,1]=True
        hits,total,gain,cost=count_pixels(source,fixed)
        self.assertFalse((gain[:,:,1]+cost[:,:,1]).any())
        for _ in range(4):
            shell=rng.random(shape[1:])<.6
            np.testing.assert_array_equal(hits.sum(0)+(shell*gain).sum((1,2)),
                                          ((fixed|shell)&source).sum((0,2,3)))
            np.testing.assert_array_equal(total.sum(0)+(shell*cost).sum((1,2)),
                                          ((fixed|shell)|source).sum((0,2,3)))

    def test_lost_vertex_or_shared_face(self):
        v=np.arange(36).reshape(2,6,3)
        f=np.array([[0,1,2],[4,3,5]])
        keep=np.arange(6)>2
        q,index=compact(v,f,keep)
        np.testing.assert_array_equal(q[:,index],v[:,f[1:]])
        keep[1]=True
        with self.assertRaises(ValueError):compact(v,f,keep)

    def test_symmetric_controls_and_mounts(self):
        v=np.array([[46.,68.,88.],[25.,31.,45.],[49.,17.,135.],
                    [49.,17.,135.],[49.,23.,97.],[49.,29.,59.],[21.,42.,57.4]])
        tag=np.array(["Body","Frame","Upright","Trim","Upright","Upright","Deck"])
        for fine in (False,True):
            h,side=basis("chariot_archer",np.vstack([v,v*[-1,1,1]]),np.tile(tag,2),fine)
            control=np.random.default_rng(4).normal(size=(h.shape[1],3))
            displacement=(h@control)*side
            np.testing.assert_allclose(displacement[:7]*[-1,1,1],displacement[7:])
            np.testing.assert_allclose(displacement[[1,6]],0.)
            np.testing.assert_allclose(displacement[2],displacement[3])
            np.testing.assert_allclose(2*displacement[4],displacement[2]+displacement[5])

    def test_projection_preserves_a_physical_buffer(self):
        x=torch.tensor([[[0.,0.,1.],[1.,0.,1.],[0.,1.,1.]]])
        y=x-torch.tensor([0.,0.,.5])
        normal,gap=separating_planes(x,y)
        np.testing.assert_allclose(normal,[[0.,0.,1.]])
        np.testing.assert_allclose(gap,[.5])
        step=feasible(np.array([[.9,0.,-.8]]),normal.numpy(),gap.numpy())
        self.assertGreaterEqual(step[0,2]+.5,.06499)
        self.assertAlmostEqual(step[0,0],.9)

    def test_only_cart_vertices_can_change(self):
        block=trimesh.creation.box()
        floor=trimesh.creation.box()
        floor.apply_translation([0,0,-1.2])
        mesh=trimesh.util.concatenate([block,floor])
        roles=np.repeat(["Body","Deck"],8)
        ids=np.arange(8)
        ref=mesh.vertices[ids].copy()
        delta=np.broadcast_to([0.,.25,0.],ref.shape).copy()
        out=fitted_body(mesh,roles,ids,ref,delta)
        np.testing.assert_array_equal(mesh.vertices[:8],ref)
        np.testing.assert_array_equal(mesh.vertices[8:],out.vertices[8:])
        np.testing.assert_array_equal(out.vertices[:8],ref+delta)
        for args in [(ids+1,ref,delta),(ids,ref+1.,delta),(ids,ref,-ref)]:
            with self.assertRaises(ValueError):fitted_body(mesh,roles,*args)

    def test_texture_evidence_accumulates_at_texel_centres(self):
        rays=torch.tensor([[0.,0.],[.75,.75],[.625,.625],[1.,1.]])
        result=support_map(rays,5,2)
        np.testing.assert_allclose(result,[[.25,.25,0.],[.25,1.25,0.],[0.,0.,1.]])

    def test_footprints_removed_and_rim_colour_isolated(self):
        texture=np.array([[190.,120.,55.],[25.,25.,185.],[160.,82.,11.]])
        target=texture.copy()
        target[0]=[80.,52.,13.]
        mask=np.ones((1,3),bool)
        role=np.array([1,2,2])
        edge=np.array([False,False,True])
        a=surface_finish(texture,target,mask,role,edge)
        texture[0]=[240.,221.,200.]
        texture[2]=[60.,50.,50.]
        b=surface_finish(texture,target,mask,role,edge)
        np.testing.assert_allclose(a[0],target[0])
        np.testing.assert_allclose(a[:2],b[:2])
        self.assertFalse(np.allclose(a[2],b[2]))

    def test_no_samples_cannot_transfer_cloth_to_wood(self):
        base=np.full((2,3),50.)
        rgb=np.array([[245.,15.,12.],[19.,14.,255.]])
        off=np.zeros(2,bool)
        material=observed_finish(base,rgb,np.zeros(2),off,off,~off,off)
        np.testing.assert_allclose(material,base*.76)