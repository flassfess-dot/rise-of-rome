import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from night_worker import save,sha
from refine_pilot_mesh import check_seams,pivots,SCALE
from refine_pilot_glb import texture_space
from refine_pilot_guard import violations
from refine_pilot_fit import acc,clamp_step,lower_radii
from refine_pilot_polish import Fabric
from refine_pilot_quality import stretch
from refine_pilot_robe import paired
from refine_pilot_series import resume,STAGES,refine
from rig_gltf import TO_GLTF


class PilotTests(unittest.TestCase):
    def test_inverse_bind_with_rotation_and_translation(self):
        matrix=np.eye(4)
        matrix[:3,:3]=[[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]]
        matrix[:3,3]=[1.2,-.3,1.8]
        result=pivots(np.linalg.inv(matrix)[None])
        np.testing.assert_allclose(result[0]*SCALE,matrix[:3,3]@TO_GLTF)

    def test_joint_order_at_seam(self):
        ids=np.array([[0,1],[1,0],[1,0]])
        weights=np.array([[.25,.75],[.75,.25],[0.,1.]])
        ref,split=np.array([0,2]),np.array([0,0,1])
        check_seams(ids,weights,ref,split,2)
        with self.assertRaises(ValueError):
            check_seams(ids[::-1],weights,ref,split,2)

    def test_uv_padding_matches_bilinear_pixel_centres(self):
        image=np.arange(18,dtype=np.uint8).reshape(2,3,3)
        uv=np.array([[.2,.3],[0,1],[1,1.]])
        coords,atlas=texture_space(uv,image)
        np.testing.assert_allclose(coords*2,uv*[2,1])
        np.testing.assert_array_equal(atlas[:2],image)
        np.testing.assert_array_equal(atlas[-1],image[-1])

    def test_collision_at_last_interval_limits_first_pose(self):
        q=torch.ones(5,7,3)
        budget=torch.full((5,7,1),2.)
        faces=torch.arange(6).reshape(2,3)
        lower_radii(budget,q,faces,torch.tensor([[79,0,1]]),16,.5)
        self.assertTrue((budget[[0,4],:6]<1.).all())
        self.assertTrue((budget[1:4]==2.).all())
        self.assertTrue((budget[:,6]==2.).all())
        np.testing.assert_array_equal(acc(torch.tensor([0.,0.,0.,1.])),[1.,0.,1.,-2.])

    def test_ground_cap_in_rotated_local_space(self):
        a=torch.tensor([[[[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]]]])
        q=clamp_step(torch.tensor([[[.7,-.3,.8]]]),a,torch.tensor(2.),torch.tensor(.25))
        np.testing.assert_allclose(q.numpy(),[[[.25,-.3,.8]]],atol=1.e-6)

    def test_inversions_in_between_keys_and_pre_skin(self):
        x=torch.tensor([[0.,0.,0.],[0.,1.,0.],[1.,0.,0.]])
        ref=x.repeat(6,1,1)
        y=ref.clone()
        y[3]=y[3,[0,2,1]]
        offset=torch.zeros(2,3,3)
        offset[1]=y[3]-x
        f=torch.tensor([[0,1,2]])
        e=torch.tensor([[0,1],[0,2],[1,2]])
        bad,edges,stats=violations(x,offset,ref,y,f,e)
        self.assertEqual(sorted(torch.cat(bad)[:,0].tolist()),[3,7])
        self.assertFalse(edges)
        self.assertLess(float(stats[0]),0.)

    def test_paired_robe_vertices_and_rigid_crook(self):
        names=["Robe.0","Robe.1","Crook","Foot.R","Foot.L"]
        ids=np.array([[0,1],[0,1],[2,2],[2,2],[4,3]])
        sk=SimpleNamespace(names=names,ids=ids,weights=np.tile([.5,.5],(5,1)))
        mesh=SimpleNamespace(vertices=np.array([[0,0,5],[0,1,5],[0,2,0],[0,2,30],[2,1,0.]]))
        a,b=paired(sk,mesh)
        self.assertEqual(set(np.r_[a,b]),{0,1})
        src=np.arange(30,dtype=np.float32).reshape(2,5,3)
        q,r,origin=refine("priest","staff",None,mesh,sk,None,None,src)
        np.testing.assert_array_equal(q,origin)
        np.testing.assert_array_equal(q[:,2],0.)
        np.testing.assert_array_equal(q[0,3],src[:,3].mean(0))
        np.testing.assert_array_equal(q[0,2:4],q[1,2:4])
        np.testing.assert_array_equal(r[:,2:4],0.)
        self.assertTrue((r[:,0]>0).all())

    def test_principal_stretch_against_svd(self):
        face=np.array([[0,1,2]])
        rest=np.array([[0.,0.,.42],[.012,0.,.42],[.004,.012,.42]])
        uv=np.tile([.85,.25],(3,1))
        mesh=SimpleNamespace(vertices=rest/SCALE,faces=face)
        sk=SimpleNamespace(names=["Robe.0","Robe.1"],ids=np.array([[0],[0],[1]]),weights=np.ones((3,1)))
        posed=(rest*np.array([2.4,1.,1.]))[None]
        before=stretch(rest,face,uv,posed)
        self.assertAlmostEqual(before["p95"],2.4)
        self.assertEqual(before["over_2"],1.)
        with patch("refine_pilot_polish.gpu",lambda x,dtype=torch.float:torch.as_tensor(x,dtype=dtype)):
            fabric=Fabric(mesh,sk,uv,face)
        p=torch.as_tensor(posed/SCALE,dtype=torch.float)
        delta=fabric.adjust(p,1.43)
        np.testing.assert_allclose(delta.sum(1).numpy(),0.,atol=.00001)
        self.assertLess(stretch(rest,face,uv,((p+delta)*SCALE).numpy())["p95"],2.4)
        self.assertEqual(float(fabric.adjust(p,2.5).norm()),0.)

    def test_checkpoint_rejects_changed_parent_or_bytes(self):
        with tempfile.TemporaryDirectory() as work:
            folder=Path(work)
            data=np.zeros((2,3,3),np.float32)
            np.savez(folder/"fit.npz",q=data)
            save(folder/"stage.json",dict(stage="coarse",parent=None,files={"fit.npz":sha(folder/"fit.npz")}))
            np.testing.assert_array_equal(resume(folder,dict(parent=None)),data)
            with self.assertRaises(ValueError):resume(folder,dict(parent="old"))
            np.savez(folder/"fit.npz",q=data+1)
            with self.assertRaises(ValueError):resume(folder,dict(stage="coarse"))
        self.assertEqual(STAGES["priest"][-2:],("staff","fabric"))


if __name__=="__main__":
    unittest.main()