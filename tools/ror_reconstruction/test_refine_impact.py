from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from refine_impact import at_times,penetration,sample_field,transforms,windows
from refine_review import valid_interval,motion_status
from refine_motion import validate


class ImpactTests(unittest.TestCase):
    def test_minimum_offset(self):
        from refine_separate import constrained
        verts=np.array([[0.,0.,0.],[2.,0.,0.],[0.,2.,0.],
                        [.4,.4,-.01],[.7,.4,.7],[.4,.7,.7]])
        mesh=SimpleNamespace(vertices=verts,faces=np.arange(6).reshape(2,3))
        sk=SimpleNamespace(parents=[-1,0],joints=np.zeros((2,3)),
             pos=np.zeros((8,2,3)),world=np.tile(np.eye(3),(8,2,1,1)),
             ids=np.zeros((6,1),int),weights=np.ones((6,1)))
        original=np.zeros((4,6,3))
        hits=np.array([[0,0,1],[1,0,1],[2,0,1]])
        sh=constrained(mesh,sk,original,hits,.1)
        from refine_correct import schedule
        t=np.arange(-16,19)%(8*1024)
        w=schedule(8,4,1024)[t]
        x=verts+np.einsum("tk,kij->tij",w,sh)
        gap=penetration(torch.tensor(x),torch.arange(6).reshape(1,2,3))
        self.assertGreater(float(gap.min()),.00035)
        self.assertLess(float(np.linalg.norm(sh,axis=-1).max()),.02)
        self.assertFalse(original.any())
        with self.assertRaises(ValueError):
            constrained(mesh,sk,original,hits,.00005,iterations=1)

    def test_four_way_change_map(self):
        from PIL import Image
        from refine_difference import change_panel
        def row(mask):
            im=Image.new("RGBA",(len(mask),1))
            for i,alpha in enumerate(mask):im.putpixel((i,0),(0,0,0,255*alpha))
            return im
        img,box,measured=change_panel(row([1,1,1,1,0,0,0,0]),
                                      row([0,0,1,1,0,0,1,1]),
                                      row([0,1,0,1,0,1,0,1]))
        self.assertEqual(measured,dict(fixed=2,remain=2,added=2))
        self.assertEqual(box,(0,0,8,1))
        self.assertEqual(img.getpixel((4,0))[-1],0)
        self.assertEqual(img.getpixel((2,0)),(255,79,128,255))
        self.assertEqual(img.getpixel((1,0)),(85,233,193,255))
        self.assertEqual(img.getpixel((0,0)),(255,185,78,255))

    def test_difference(self):
        from PIL import Image
        from refine_difference import panel
        r=Image.new("RGBA",(4,3))
        m=r.copy()
        for img in (r,m):
            img.putpixel((1,2),(0,0,0,128))
            img.putpixel((0,0),(255,255,255,127))
        r.putpixel((3,1),(255,255,255,255))
        m.putpixel((2,2),(0,0,0,255))
        delta,box,info=panel(r,m)
        self.assertEqual(box,(1,1,4,3))
        self.assertEqual(info,dict(iou=1/3,source=2,missing=1,extra=1))
        self.assertEqual(delta.getpixel((0,0))[3],0)
        self.assertEqual(delta.getpixel((3,1)),(255,188,75,255))
        self.assertEqual(delta.getpixel((2,2)),(255,86,127,255))

    def test_windows_wrap_loop(self):
        hit=np.array([[0,1,3],[1,1,3],[1,3,7]])
        got=windows(hit,30)
        self.assertEqual(len(got),225)
        self.assertEqual(got[0],0)
        self.assertEqual(got[-1],30*1024-1)
        self.assertEqual(len(windows(np.empty((0,3),int),30)),0)

    def test_shortest_arc_equivalence(self):
        rng=np.random.default_rng(42)
        skin=SimpleNamespace(parents=[-1,0,1],joints=rng.normal(size=(3,3)),
             pos=rng.normal(size=(5,3,3)),
             world=Rotation.random(15,random_state=rng).as_matrix().reshape(5,3,3,3))
        times=np.array([0,5,16,29,30,73,79])
        all_samples=sample_field(skin,16)
        np.testing.assert_allclose(at_times(skin,times,16),all_samples[times],atol=1.e-12)
        w=torch.tensor([[.6,.4],[.3,.7]],dtype=torch.float64)
        ids=torch.tensor([[0,2],[1,2]])
        field=torch.as_tensor(all_samples[times])
        got=transforms(field,ids,w)
        expected=.6*field[:,0]+.4*field[:,2]
        torch.testing.assert_close(got[:,0],expected)
        torch.testing.assert_close(got[:,1],.3*field[:,1]+.7*field[:,2])

    def test_separating_planes(self):
        v=torch.tensor([[[0.,0.,0.],[2.,0.,0.],[0.,2.,0.],
                         [.4,.4,1.],[.65,.4,1.],[.4,.4,2.]]])
        pair=torch.tensor([[[0,1,2],[3,4,5]]])
        self.assertAlmostEqual(float(penetration(v,pair)),1.)
        v[0,3,2]=-1.
        self.assertLess(float(penetration(v,pair)),0.)
        torch.testing.assert_close(penetration(v,pair),penetration(v,pair.flip(1)))

    def test_confirmation(self):
        digest="e"*64
        record=dict(digest=digest,samples=3840,times=[12,19],count=3,replay=.00003,blender=[[12,0],[19,0]])
        scan=validate(record,digest,30)
        self.assertEqual(scan["hits"],0)
        self.assertFalse(motion_status(dict(motion=scan)))
        partial=validate(dict(record,blender=[[12,0]]),digest,30)
        self.assertTrue(partial["partial"])
        self.assertTrue(motion_status(dict(motion=partial)))
        flagged=validate(dict(record,blender=[[12,2],[19,0]]),digest,30)
        self.assertEqual(flagged["hits"],1)
        self.assertEqual(flagged["pairs"],2)
        self.assertEqual(flagged["positions"],[12])
        self.assertTrue(motion_status(dict(motion=flagged)))
        for bad in (dict(samples=5760),dict(digest="a"*64),dict(replay=.03),dict(times=[19,12]),
                    dict(times=[3840]),dict(count=1),dict(blender=[[12,0],[12,0]]),dict(blender=[])):
            with self.assertRaises(ValueError):validate(dict(record,**bad),digest,30)

    def test_isolate_basket(self):
        from refine_impact import split_rigid
        m=SimpleNamespace(faces=np.arange(9).reshape(3,3),vertices=np.array([
            [0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,.002],[1.,0.,.002],[0.,1.,.002],
            [0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]))
        sk=SimpleNamespace(ids=np.zeros((9,1),int),weights=np.ones((9,1)))
        sh=np.zeros((2,9,3))
        hits=np.array([[101,0,1],[101,0,2],[102,1,2]])
        keep,times=split_rigid(m,sk,sh,hits,np.arange(6))
        self.assertEqual(times,[101])
        np.testing.assert_array_equal(keep,hits[1:])
        sh[1,3,2]=.02
        with self.assertRaises(ValueError):split_rigid(m,sk,sh,hits,np.arange(6))
        with self.assertRaises(ValueError):split_rigid(m,sk,sh*0,hits,np.arange(9))

    def test_interval_gate(self):
        record=dict(samples=3840,before=1,post_turn=0,steps=128,local_steps=1024,local_samples=217,
                    times=[0],solve="run_a",hash="a"*64,output="b"*64,
                    after=0,local_after=0,maximum_px=0.,vertices=0,
                    turns=[[[[1,2,3],[2,1,4]],[[1,4,3],[2,3,4]]]])
        def test(r):
            return valid_interval(dict(glb="b"*64,samples=120,topology=dict(vertices_after_weld=200),
                                       corrective=dict(interval=r)))
        self.assertTrue(test(record))
        def attached(rec):
            return valid_interval(dict(glb="b"*64,samples=120,topology=dict(vertices_after_weld=200),
                                       corrective=dict(attachment=dict(kind="basket"),interval=rec)))
        rigid=dict(source=[0,5],check=[0,4,40],blender=[[0,0],[4,0],[40,0]])
        self.assertTrue(attached(dict(record,rigid_check=rigid)))
        self.assertFalse(attached(record))
        self.assertFalse(test(dict(record,rigid_check=rigid)))
        for bad in (dict(check=[0]),dict(source=[5]),dict(blender=[[0,0],[4,1],[40,0]])):
            self.assertFalse(attached(dict(record,rigid_check=dict(rigid,**bad))))
        for bad in (dict(steps=64),dict(local_samples=216),dict(after=1),dict(local_after=1),
                    dict(maximum_px=.7),dict(output="c"*64),dict(turns=[]),dict(turns=[[[],[]]]),
                    dict(times=[3840]),dict(times=[]),dict(post_turn=2)):
            self.assertFalse(test(dict(record,**bad)))
        part=dict(vertices=[100,101,102,103,204,205],diameter_px=1.5,supported=0,visible=7,background=0,
                  identical_masks=960)
        self.assertTrue(test(dict(record,gap=.001,radius=16)))
        self.assertFalse(test(dict(record,gap=.001)))
        self.assertFalse(test(dict(record,gap=.0003,radius=0)))
        self.assertFalse(test(dict(record,gap=.1,radius=12)))
        shell=dict(record,turns=[],shell=part)
        self.assertTrue(test(shell))
        for bad in (dict(diameter_px=2.1),dict(supported=1),dict(visible=18),dict(identical_masks=959)):
            self.assertFalse(test(dict(shell,shell=dict(part,**bad))))
        empty=dict(record,post_turn=1,vertices=8,maximum_px=.11,turns=[])
        self.assertTrue(test(empty))
        self.assertFalse(test(dict(empty,vertices=0)))


if __name__=="__main__":unittest.main()