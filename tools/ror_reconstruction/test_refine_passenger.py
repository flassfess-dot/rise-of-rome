"""Motion, contact, cropping and aperture invariants for the passenger pass."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from refine_passenger_fit import Passenger,acceleration,opening,repair,smooth_time
from refine_rim_movie import portrait
from refine_wood_fit import Wood
from refine_wood_delivery import proof


class PassengerTests(unittest.TestCase):
    def test_blend_precedes_joint_rotation(self):
        rot=torch.tensor([[[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]])
        a=SimpleNamespace(w=torch.tensor([[1.,0.],[.5,.5],[0.,1.]]),orig=torch.zeros((3,1,3)),
                          rot=rot.expand(3,1,-1,-1))
        d=torch.tensor([[[2.,0.,0.]],[[0.,4.,0.]]])
        expected=torch.tensor([[[0.,2.,0.]],[[-2.,1.,0.]],[[-4.,0.,0.]]])
        torch.testing.assert_close(Passenger.pose(a,d),expected)

    def test_collision_query_keeps_bind_pose(self):
        d=torch.full((3,2,3),.25)
        a=SimpleNamespace(input=torch.zeros((4,3,3)),whole=torch.tensor([True,False,True]),
                          pose=lambda x:x,mesh=None,k=None)
        with patch("refine_wood_fit.detect",return_value=[]) as detect:
            self.assertIsNone(Wood.contacts(a,d))
            pts=detect.call_args.args[1]
            self.assertEqual(pts[0].abs().sum(),0.)
            self.assertEqual(pts[:,1].abs().sum(),0.)
            torch.testing.assert_close(pts[1:,a.whole],d)
        self.assertEqual(a.input.abs().sum(),0.)

    def test_repair_uses_both_time_grids(self):
        base=torch.zeros((24,3,3))
        pose=torch.zeros((45,3,3))
        a=SimpleNamespace(prev=base,orig=pose,rot=torch.eye(3).expand(45,3,3,3),
                          pose=lambda d:pose,proj=torch.zeros((24,45)))
        seen=[]
        def metric(actor,old,ref,trial,live,rest):
            self.assertIs(old,ref)
            self.assertEqual(old.shape,trial.shape)
            seen.append(len(old))
            return torch.zeros_like(trial)
        with patch("refine_passenger_fit.metric",metric):
            repair(a,base,None,torch.ones((1,3,1)),2)
        self.assertEqual(seen,[24,45,24,45])

    def test_smoothing_wraps_at_the_last_frame(self):
        d=torch.zeros((45,2,3))
        d[0,:,1]=2.
        a=SimpleNamespace(rot=torch.eye(3).expand(45,2,3,3),proj=torch.eye(45),
                          pose=lambda x:x,orig=torch.zeros_like(d))
        result=smooth_time(a,d,torch.tensor([[[4.],[0.]]]),18)
        self.assertGreater(result[-1,0,1],0.)
        torch.testing.assert_close(result[-1],result[1])
        self.assertEqual(result[:,1].abs().sum(),0.)
        self.assertLess(float(acceleration(result).norm(dim=2).max()),.425)

    def test_portrait_contains_every_position_and_its_border(self):
        before=np.zeros((45,3,3))
        after=before.copy()
        after[44,1,:2]=[120.,-92.]
        before[1,2,:2]=[-81.,102.]
        desired=np.array([1,2])
        wide,detail=portrait(before,after,desired,(-80,-85,118,101))
        x,y,u,v=detail
        self.assertLessEqual(x,-81)
        self.assertLessEqual(y,-92)
        self.assertGreater(u,120)
        self.assertGreater(v,102)
        self.assertTrue(wide[0]<x<u<wide[2] and wide[1]<y<v<wide[3])
        self.assertLess(abs((v-y)/(u-x)-552/448),.01)

    def test_aperture_correction_is_local_and_constant_across_keys(self):
        old=torch.zeros((3,2,2),dtype=torch.bool)
        roi=torch.ones_like(old)
        order=torch.ones(3)
        v=torch.zeros((3,1,2,3))
        v[:,:,1,0]=50.
        def render(d):
            cur=old.clone()
            if d[0,0,0]>0:cur[0,0,0]=True
            return cur.sum((1,2)),cur,order,v
        with patch("refine_passenger_fit.rear_coverage",return_value=(render,old,roi)), \
             patch("refine_passenger_fit.smooth_time",side_effect=lambda a,t,b,n:t), \
             patch("refine_passenger_fit.secure",side_effect=lambda a,t,*x,**k:(t,None)), \
             patch("refine_passenger_fit.check",return_value=dict(worst=2.,acc=.4,gain=2.)), \
             patch("builtins.print"):
            r=opening(None,torch.ones((3,2,3)),None,None,None)
        self.assertEqual(r[:,0].sum(),0.)
        self.assertEqual(r[:,1].sum(),9.)

    def test_reject_one_extra_error_in_the_rear_opening(self):
        rec=dict(checks=dict(checked=91,separation_error_px=.00001))
        rig=dict(proof=dict(sampled=5760,narrow=0,signals=0,minimum=None))
        body=dict(samples=721,loop_px=0.,narrow=0)
        rear=dict(error=1799/45,minimum=311,same=45)
        data=dict(summary=dict(worse=0,before=dict(mae=18.,mean=.95),after=dict(mae=17.,mean=.96)),
                  rear=[rear,dict(rear,error=1800/45)])
        with self.assertRaises(ValueError):proof(data,body,rec,rig)
        data["rear"][1]=dict(rear,minimum=0)
        with self.assertRaises(ValueError):proof(data,body,rec,rig)
        data["rear"][1]=dict(rear,same=44)
        with self.assertRaises(ValueError):proof(data,body,rec,rig)
        data["rear"][1]=dict(rear)
        proof(data,body,rec,rig)