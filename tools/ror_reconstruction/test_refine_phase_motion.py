"""Cross-frame tests for visibility, a shared RGB atlas and the closing transition."""
import os
import unittest

import numpy as np
import torch

from refine_color import TemporalLinks
from refine_contours import Kernels,gpu
from refine_phase_colour import balance,errors
from refine_phase_motion import derivatives,summary,transition
from refine_silhouette_fit import temporal_step,restore_phases
from refine_carried import around
from refine_phase_search import Search,choose,rank
from refine_phase_publish import gate,transitions
import tempfile
from pathlib import Path


class MotionTests(unittest.TestCase):
    def test_no_gain_can_cover_a_lost_view(self):
        ref=np.full(32,.97)
        score=ref.copy()
        score[1]-=.0003
        trial=score+.01
        trial[2]=ref[2]-.0004
        self.assertIsNone(choose([trial],score,ref))
        second=ref.copy()
        second[1]-=.0002
        self.assertEqual(choose([trial,second,ref],score,ref),2)
        self.assertEqual(choose([trial,second],score,ref),1)
        with self.assertRaises(ValueError):rank(score[:-1],ref[:-1])
        trial[-1]=np.nan
        with self.assertRaises(ValueError):rank(trial,ref)

    def test_local_patch_keeps_pinned_vertices_and_cap(self):
        from types import SimpleNamespace
        search=Search.__new__(Search)
        search.cap=.01
        search.basis=np.eye(3)[None]
        search.model=SimpleNamespace(faces=torch.tensor([[0,1,2],[2,3,4],[4,5,6]]))
        q=torch.zeros((7,3))
        a=torch.eye(3)[None].repeat(7,1,1)
        pinned=torch.zeros(7,dtype=torch.bool)
        pinned[1]=True
        import refine_phase_search
        from unittest.mock import patch
        with patch.object(refine_phase_search,"gpu",lambda a:torch.tensor(a,dtype=torch.float32)):
            proposals=list(search.local(q,q,a,pinned,{0,1,2},0))
        self.assertEqual(len(proposals),24)
        np.testing.assert_array_equal(np.array(proposals)[:,[1,5,6]],0.)
        self.assertLessEqual(np.max(abs(np.array(proposals))),.010001)
        self.assertAlmostEqual(proposals[1][3,0],.0002)

    def test_small_footprint_and_geometry(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import refine_phase_search
        search=Search.__new__(Search)
        search.cap=.04
        x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
        search.original=x
        search.model=SimpleNamespace(faces=torch.tensor([[0,1,2]]),edges=torch.tensor([[0,1],[1,2],[0,2]]))
        search.field=torch.eye(3,4)[None,None].repeat(1,3,1,1)
        with patch.object(refine_phase_search,"gpu",lambda a:torch.tensor(a,dtype=torch.float32)):
            self.assertTrue(search.feasible(0,x.numpy()*.05))
            self.assertFalse(search.feasible(0,x.numpy()*.4))
            self.assertFalse(search.feasible(0,x.numpy()*(-.8)))
        g=x.clone()
        g[2]=0.
        probes=list(search.clusters(torch.zeros_like(x),torch.zeros_like(x),g))
        self.assertTrue(probes)
        self.assertLessEqual(np.max(abs(np.asarray(probes))),.040001)
        np.testing.assert_array_equal(np.array(probes)[:,[0,2]],0.)

    def test_links_keep_direction_and_pixel(self):
        maps=TemporalLinks()
        for row in ([[1,1],[0,1]],[[1,0],[1,1]],[[1,1],[0,0]]):
            valid=torch.tensor(row,dtype=torch.bool)
            maps.append(valid,int(valid.sum()))
        links=maps.close().numpy()
        np.testing.assert_array_equal(links,[[6,3],[7,-1],[-1,5],[0,6],[-1,-1],
                                             [2,-1],[3,0],[-1,1]])

    def test_missing_frame_cannot_be_bridged(self):
        maps=TemporalLinks()
        for v in [True,False,True]:maps.append(torch.tensor([v]),int(v))
        np.testing.assert_array_equal(maps.close(),[[1,-1],[-1,0]])

    def test_local_bvh_keeps_crossing_triangles(self):
        points=np.array([[-2.,0,0],[2.,0,0],[0.,3,0],[0.,4,5],[0.,5,5],[0.,3,6]])
        groups=[np.zeros((2,3))]
        ids=np.array([[0,1,2],[3,4,5]])
        np.testing.assert_array_equal(around(points,ids,groups,1.),[True,False])
        groups.append(points[3:4])
        np.testing.assert_array_equal(around(points,ids,groups,1.),[True,True])

    def test_rollback_affects_only_matching_key_and_soft_neighbours(self):
        faces=torch.tensor([[0,1,2],[1,2,3],[2,3,4]])
        q=np.ones((7,5,3),np.float32)
        protected=np.zeros((7,5),bool)
        protected[:,4]=True
        out,mask=restore_phases(faces,q,q*0.,{0:{0}},protected,0)
        np.testing.assert_allclose(out[:,0,0],[0.,.69,1.,1.,1.,1.,.69])
        np.testing.assert_array_equal(out[:,4],0.)
        np.testing.assert_array_equal(out[0,:4,1],[0.,.5,.5,1.])
        self.assertEqual(int(mask.sum()),8)
        self.assertEqual(int(protected.sum()),7)
        with self.assertRaises(ValueError):restore_phases(faces,q,q*0.,{0:{0}},mask,0)

    def test_soft_recovery_does_not_lock_invalid_rest(self):
        faces=torch.tensor([[0,1,2],[1,2,3]])
        q=np.ones((7,4,3),np.float32)
        protected=np.zeros((7,4),bool)
        out,mask=restore_phases(faces,q,q*0.,{6:{0}},protected,0,relaxed=True)
        self.assertAlmostEqual(out[6,0,0],0.)
        self.assertAlmostEqual(out[0,0,0],.69)
        self.assertFalse(mask.any())

    def test_publishing_checks_frames_and_temporal_errors_separately(self):
        a=dict(before=dict(mean=.98,mae=15.),after=dict(mean=.99,mae=14.),worse=0)
        motion=dict(outline=[.017,.015],rgb=[10.,9.99])
        self.assertEqual(gate(a,a,motion),"accepted")
        self.assertEqual(gate(a,dict(a,worse=1),motion),"frame")
        self.assertEqual(gate(a,a,dict(motion,rgb=[10.,10.1])),"motion")
        self.assertEqual(gate(a,a,dict(motion,outline=[.012,.013])),"motion")

    def test_temporal_measurement_integrity_includes_seam(self):
        table=np.tile([8,6,2,1,302,299],(32,45,1)).astype(np.int64)
        stats=dict(all=summary(table),seam=summary(table[:,[-1]]))
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"pairs.npy"
            np.save(p,table)
            transitions(p,1440,stats)
            with self.assertRaises(ValueError):transitions(p,960,stats)
            table[3,-1,4]=110
            np.save(p,table)
            with self.assertRaises(ValueError):transitions(p,1440,stats)

    def test_signed_changes_and_common_domain(self):
        black=np.zeros((1,2,4),np.uint8)
        black[:,:,3]=255
        white=np.full_like(black,255)
        gap=white.copy()
        gap[0,1,3]=0
        row=transition((black,white,black),(white,black,gap))
        self.assertEqual(row,[2,1,0,1,1530,0])
        both=summary(np.array([[row,row]]))
        self.assertEqual(both["rgb"],[510.,0.])
        self.assertEqual(both["outline"],[0.,.5])
        self.assertEqual(both["improved"],[0,2])
        self.assertEqual(both["worse"],[2,0])

    def test_periodic_smoothing_and_derivatives(self):
        start=torch.zeros((5,1,3))
        q=start.clone()
        q[0,0,0]=1.
        t=temporal_step(q,start,.01,12.)
        np.testing.assert_allclose(t[:,0,0],[.76,.12,0.,0.,.12])
        self.assertLess(derivatives(t.numpy())["acceleration_rms"],derivatives(q.numpy())["acceleration_rms"])
        with self.assertRaises(ValueError):temporal_step(q,start,.01,65.)

    def test_different_sizes_or_no_visibility(self):
        x=np.zeros((2,2,4),np.uint8)
        with self.assertRaises(ValueError):transition((x,x,x),(x,x,x[:1]))
        with self.assertRaises(ValueError):transition((x,x,x),(x,x,x))


@unittest.skipUnless(os.name=="nt" and torch.cuda.is_available(),"Requires Windows CUDA runtime")
class TemporalAtlasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k=Kernels()

    def test_native_bilinear_and_sign(self):
        rays=gpu([[.5,.5,20,20,20],[1.,1.,0,0,0],[0.,0.,1,1,1]])
        atlas=gpu(np.arange(4).reshape(2,2,1)*np.array([2.,4.,8.]))
        out=errors(self.k,rays,atlas)
        np.testing.assert_allclose(out.cpu(),[[17,14,8],[-6,-12,-24],[1,1,1]])

    def test_joint_update_and_protected_colour(self):
        start=np.full((2,2,3),100,np.uint8)
        mask=np.array([[False,True],[False,False]])
        rays=gpu([[0.,0.,105,105,105],[1.,0.,100,100,100],[1.,1.,105,105,105]])
        edges=gpu([[2,1],[0,2],[1,0]],torch.int32)
        new=balance(self.k,rays,edges,start,start,mask,1.,passes=12,limit=3)
        np.testing.assert_array_equal(new[~mask],100)
        self.assertTrue(np.all(new[mask]<100))
        self.assertTrue(np.all(new[mask]>=97))
        independent=balance(self.k,rays,edges,start,start,mask,0.,passes=12,limit=3)
        np.testing.assert_array_equal(independent,start)
        edges[2,1]=3
        with self.assertRaises(ValueError):balance(self.k,rays,edges,start,start,mask,1.)


if __name__=="__main__":
    unittest.main()