"""Regression cases for transferring the body without moving other objects."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import trimesh

from refine_rim_export import normals
from refine_wood_attribution import difference
from refine_wood_colour import inside,lining,restore
from refine_wood_delivery import proof
from refine_wood_fit import Wood,secure
from rig_gltf import TO_GLTF


class FrameTests(unittest.TestCase):
    def test_metric_receives_whole_reference_stack(self):
        v=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
        old=torch.stack([v,v*1.03])
        a=SimpleNamespace(n=3,v=v,prev=old,orig=old,faces=torch.tensor([[0,1,2]]),
                          edges=torch.tensor([[0,1],[0,2],[1,2]]),
                          contacts=lambda d:None,pose=lambda d:old+d)
        def metric(model,base,ref,trial,live,rest):
            self.assertFalse(rest)
            self.assertEqual(base.shape,trial.shape)
            self.assertIs(base,ref)
            self.assertEqual(base.data_ptr(),ref.data_ptr())
            self.assertEqual(base.shape,(3,3,3))
            return torch.zeros_like(trial)
        with patch("refine_wood_fit.metric",metric):
            delta,state=secure(a,torch.zeros_like(v),torch.ones((3,1)),torch.ones(3))
        self.assertEqual(state["area"],1.)
        self.assertEqual(delta.abs().max().item(),0.)

    def test_priority_distinguishes_views(self):
        n=32
        a=SimpleNamespace(n=3,faces=None,edges=[[0,1]],cams=None,sdf=None,s=1)
        a.truth=torch.ones((1,n,1,1),dtype=torch.bool)
        a.union=torch.full((1,n),100.)
        a.ref=torch.zeros((1,n))
        a.ref[0,2]=100.
        a.raster=lambda p:(None,torch.zeros((1,n,1,1)))
        seen=[]
        a.k=SimpleNamespace(call=lambda *params:seen.append(params[-1]))
        Wood.target(a,torch.zeros((1,3,3)),1.,2.,4.)
        self.assertEqual(seen[0].shape,(1,n))
        self.assertGreater(float(seen[0][0,2]),float(seen[0][0,3]))
        self.assertEqual(float(seen[0][0,3]),1.)

    def test_weld_normals_across_texture_seams(self):
        v=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
        faces=np.array([[0,1,2],[0,2,3]])
        ids=faces.ravel()
        mesh=trimesh.Trimesh(v,faces,process=False)
        disp=np.zeros_like(v)
        disp[1,2]=.25
        streams=[np.arange(6),disp[ids]@TO_GLTF.T,np.zeros((6,3))]
        p=dict(indices=0,targets=[dict(POSITION=1,NORMAL=4),dict(POSITION=2,NORMAL=5)])
        with patch("refine_rim_export.accessor",lambda t,b,i:streams[i]):
            result=normals(None,None,p,ids,mesh,1.)
            self.assertEqual(set(result),{4})
            np.testing.assert_array_equal(result[4][[0,2]],result[4][[3,4]])
            test=trimesh.Trimesh(v+disp,faces,process=False)
            np.testing.assert_allclose(result[4]@TO_GLTF+mesh.vertex_normals[ids],test.vertex_normals[ids])
            streams[1][3,2]=1.
            with self.assertRaises(ValueError):normals(None,None,p,ids,mesh,1.)

    def test_interior_uses_surface_orientation(self):
        coords=np.array([[-1.,0.,0.],[1.,0.,0.],[0.,0.,1.]])
        xyz=np.vstack([coords,coords])
        uv=np.array([[.15,.15],[.3,.15],[.2,.3],[.75,.7],[.9,.7],[.8,.85]])
        faces=np.array([[0,1,2],[3,5,4]])
        result=inside(xyz,faces,uv,np.ones(len(xyz),bool),60)
        self.assertTrue(result[46,48])
        self.assertFalse(result[11,11])

    def test_driver_colours_stay_off_the_lining(self):
        blue=np.array([[14,14,65],[8,11,45]],np.uint8)
        warm=np.array([[221,189,136],[135,111,85]],np.uint8)
        clean=lining(blue,warm)
        self.assertTrue((clean[:,0]<=blue[:,0]+20).all())
        self.assertTrue((clean[:,2]>clean[:,0]).all())
        self.assertTrue((clean[:,2]>clean[:,1]).all())

    def test_empty_plate_is_independent(self):
        bare=np.full((4,4,3),23,np.uint8)
        occupied=bare+4
        wall=np.eye(4,dtype=bool)
        other=np.ones((4,4),bool)
        other[:,0]=False
        ids=np.arange(3)
        v=np.zeros((3,3))
        with patch("refine_wood_colour.inside",return_value=wall), \
                patch("refine_wood_colour.balance",return_value=np.full_like(bare,127)), \
                patch("refine_wood_colour.colour_mask",return_value=other):
            independent,assembled=restore(None,None,None,occupied,bare,np.ones_like(wall),
                    ids,None,None,np.array(["Body"]*3),v,True)
        np.testing.assert_array_equal(independent[wall|~other],bare[wall|~other])
        np.testing.assert_array_equal(assembled[wall],occupied[wall])
        self.assertTrue((independent[other&~wall]>23).all())

    def test_do_not_ship_better_geometry_with_worse_colour(self):
        rec=dict(checks=dict(checked=91,separation_error_px=.00001))
        rig=dict(proof=dict(sampled=5760,narrow=34,signals=2,minimum=.5))
        body=dict(samples=721,loop_px=0.,narrow=0)
        data=dict(summary=dict(worse=0,before=dict(mae=18.,mean=.95),after=dict(mae=19.,mean=.96)),rear=None)
        with self.assertRaises(ValueError):proof(data,body,rec,rig)
        data["summary"]["after"]["mae"]=17.
        proof(data,body,rec,rig)
        rig["proof"]["minimum"]=-.01
        with self.assertRaises(ValueError):proof(data,body,rec,rig)

    def test_missing_beside_one_actor_and_excess_on_another(self):
        pix=np.zeros((4,5,2))
        pix[1,2]=[1,78]
        pix[2,4]=[2,6]
        truth=np.zeros((4,5),bool)
        truth[1,1:3]=True
        data=np.zeros((2,2,8),int)
        hit,lost,extra=difference(pix,truth,data)
        self.assertEqual((hit.sum(),lost.sum(),extra.sum()),(2,1,1))
        self.assertEqual(data[0,0,2],1)
        self.assertEqual(data[1,1,0],1)