import copy
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from refine_articulation import arc,branch,interpolate,rotation
from refine_hoof import bands,observe
from refine_hoof_fit import envelope
from refine_review import valid_surface_patch


class ForelegTests(unittest.TestCase):
    def test_spherical_interpolation_including_last_interval(self):
        angles=np.array([[0.,0.,0.],[.001,0.,0.],[.42,.8,-.3],[-.35,-.65,.9]])
        world=Rotation.from_rotvec(angles)
        r=torch.tensor(world.as_matrix()[:,None],requires_grad=True)
        sampled=arc(r)[:,0]
        np.testing.assert_allclose(sampled[::16].detach(),r[:,0].detach(),atol=1.e-9)
        for t in range(4):
            step=(world[t].inv()*world[(t+1)%4]).as_rotvec()
            expected=world[t]*Rotation.from_rotvec(np.arange(16)[:,None]*step/16)
            np.testing.assert_allclose(sampled[16*t:16*t+16].detach(),expected.as_matrix(),atol=1.e-8)
        sampled.sum().backward()
        self.assertTrue(torch.isfinite(r.grad).all())
        v=torch.arange(4,dtype=torch.double)[:,None,None]
        self.assertEqual(float(interpolate(v)[-1]),3/16)
        np.testing.assert_allclose(rotation(torch.zeros(1,1,3))[0,0],np.eye(3))

    def test_branch_includes_children(self):
        skin=SimpleNamespace(names=["Root","Surface.001","Surface.002","Surface.003"],parents=[-1,0,1,1])
        self.assertEqual(branch(skin,[3,1,2]),[1,0,1])
        for bad in ([1],[0,1,2,3],[],[2,2],[4]):
            with self.assertRaises(ValueError):branch(skin,bad)

    def test_measurement_tracks_front_only(self):
        cloud=np.stack(np.meshgrid(np.arange(12,18),np.arange(-28,-20),np.arange(5,70)),axis=-1).reshape(-1,3)
        data=np.vstack([cloud,cloud*[-1,1,1]-[0,0,15],cloud*[1,-1,1]-[0,0,20]])
        guides,heights=observe([data,data+[0,0,4]])
        np.testing.assert_array_equal(heights,[5,9])
        np.testing.assert_allclose(guides[1]-guides[0],np.tile([0.,0.,4.],(6,1)))
        np.testing.assert_allclose(np.roll(envelope(30,0.,7.),6),envelope(30,6.,7.))
        with self.assertRaises(ValueError):observe([cloud*[-1,1,1]])
        with self.assertRaises(ValueError):bands(cloud,np.zeros((len(cloud),4)))

    def test_protected_pixels_and_trajectory(self):
        common=dict(iou=.8,pixels=8,union=10,common=6,rgb_mae=17.)
        orig=dict(heights=[8.]*30,height_max=7.,height_mae=7.,hit=1,union=2,iou=.5,angular_step=120.,
                  compression=.1,stretch=3.,strain=.05,peak_speed=30.,peak_change=20.)
        now=dict(heights=[1.5]*30,height_max=.5,height_mae=.5,hit=2,union=2,iou=1.,angular_step=50.,
                 compression=.2,stretch=2.,strain=.04,peak_speed=20.,peak_change=10.,reversals=0,area_ratio=.15)
        merge=dict(vertices=12,diameter_px=4.,contacts=10,protected=1,background=7,joint=1)
        data=dict(frames=30,views=32,landmarks=10,reference=[1.]*30,controls=[2,3],radius=13,
                  weight_count=20,affected=80,body_vertices=1100,interpolation_px=.0001,weight_max=.02,
                  merged=[merge],retained=2,replaced=1,contacts=120,before=orig,after=now)
        patch=dict(source="a",output="b",footprints=960,samples=480,vertices=12,crossings=10,lost=[],
                   protected=3,background=7,visible=14,diameter_px=4.,radius=6,before=common,after=common,hoof=data)
        candidate=dict(samples=120,glb="b",bones=4,corrective=dict(surface_patch=patch,parent=dict(hash="a")))
        self.assertTrue(valid_surface_patch(candidate))
        for bad in (dict(height_max=0.),dict(heights=[1.]*30),dict(heights=[1.5]*29),dict(reversals=1),
                    dict(hit=1),dict(angular_step=95.),dict(peak_speed=31.),dict(area_ratio=.03)):
            changed=copy.deepcopy(candidate)
            changed["corrective"]["surface_patch"]["hoof"]["after"].update(bad)
            self.assertFalse(valid_surface_patch(changed))
        patch["lost"]=[[2,3,4,5]]
        self.assertFalse(valid_surface_patch(candidate))


if __name__=="__main__":
    unittest.main()