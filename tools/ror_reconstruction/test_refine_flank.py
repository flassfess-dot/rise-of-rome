"""Checks for flank-only fitting, shaft shadows and independently held projections."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from refine_actor_stage import Stage
from refine_flank_audit import errors
from refine_flank_colour import barycentric,interpolate,corridor
from refine_flank_release import compare,check_flanks
from refine_flank_shape import sides,bend


class FlankTests(unittest.TestCase):
    def test_planar_pair_and_fold(self):
        q=torch.tensor([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,-1.,0.]]])
        e=torch.tensor([[0,1,2,3]])
        self.assertEqual(float(bend(q,e)),0.)
        q[0,3]=torch.tensor([0.,0.,1.])
        self.assertEqual(float(bend(q,e)),1.)

    def test_only_horse_flesh_inside_the_window_is_faired(self):
        q=np.array([[21,-82,100],[21,-82,100],[3,-82,100],[21,-30,45],[28,-20,139]])
        score=sides(q[None],np.array(["Horse","Shaft","Horse","Horse","Horse"]))
        np.testing.assert_array_equal(score,[1.,0.,0.,0.,0.])
        for name in ("chariot","chariot_archer"):
            np.testing.assert_array_equal(corridor(name,q),corridor(name,q*[-1,1,1]))

    def test_uv_padding_inherits_the_nearest_surface(self):
        uv=np.array([[1.,1.],[5.,1.],[1.,5.]])/6.
        pos=np.column_stack([6.*uv,np.ones(3)])
        pix,corners,bary,dist=barycentric(uv,np.array([[0,1,2]]),7)
        points=interpolate(pos,corners,bary)
        self.assertTrue(np.all(bary>=0.))
        y,x=pix
        at=(x==2)&(y==2)
        np.testing.assert_allclose(points[at],[[2.,2.,1.]])
        rim=(x==0)&(y==2)
        np.testing.assert_allclose(points[rim],[[1.,2.,1.]])
        self.assertEqual(dist[rim].item(),1.)

    def test_matching_excludes_background_and_newly_exposed_points(self):
        ref=np.full((1,5,4),255,np.uint8)
        ref[0,0]=[0,0,240,255]
        old=ref.copy()
        old[0,0,:3]=0
        old[0,1,:3]=245
        old[0,2,3]=0
        after=ref.copy()
        after[0,3,3]=0
        pole=ref.copy()
        pole[0,4,3]=0
        self.assertEqual(errors(ref,old,after,pole),[[1,80.,0.],[1,10.,0.]])

    def test_shadow_needs_both_the_caster_and_the_receiver(self):
        a=Stage.__new__(Stage)
        a.atlas,a.occupied,a.coupled="base","both","shafts"
        a.lib=a.uv=None
        a.tri={k:k for k in (3,5,6,7)}
        a.ids=np.arange(3)
        with patch("refine_actor_stage.render",side_effect=lambda *v:v[4]):
            self.assertEqual([a.draw(np.zeros(3),k,8) for k in a.tri],
                             ["shafts","base","both","both"])

    def test_reject_one_changed_outline_and_a_reused_angle(self):
        data=np.full((32,45,2,3),.95)
        step=data.copy()
        step[:,:,1,2]=.9
        compare(data,data,step)
        step[18,13,1,0]=.97
        with self.assertRaises(ValueError):compare(data,data,step)
        result=dict(donor="abc",frames=450,angles=[1,3,13,15,17,18,19,29,30,31],
                    cloth=[8.,3.],coat=[9.,1.],weighted=[8.5,2.],pixels=[60,60],better=340)
        info=dict(before=dict(angle=14,sharp=15,energy=.2),after=dict(angle=10,sharp=8,energy=.13))
        check_flanks(info,result,"abc")
        result["angles"][0]=16
        with self.assertRaises(ValueError):check_flanks(info,result,"abc")


if __name__=="__main__":unittest.main()