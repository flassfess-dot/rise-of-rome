import copy
import unittest

import torch

from refine_resurface import signed_distance
from refine_review import valid_surface_patch


class DistanceTests(unittest.TestCase):
    def test_winding_and_nearest_point(self):
        tri=torch.tensor([[[[-1.,-1.],[1.,-1.],[0.,1.]],
                           [[2.,-3.],[2.,2.],[3.,1.]],
                           [[3.,4.],[4.,5.],[4.,4.]]]])
        d=signed_distance(tri)
        self.assertAlmostEqual(d[0,0].item(),-1./5**.5,places=5)
        self.assertTrue(torch.allclose(d[0,1:],torch.tensor([2.,5.])))
        self.assertTrue(torch.allclose(d,signed_distance(tri.flip(2))))

    def test_degenerate_triangles_cannot_prove_coverage(self):
        tri=torch.zeros(1,1,3,2,requires_grad=True)
        d=signed_distance(tri)
        self.assertGreater(float(d.detach()),0)
        d.sum().backward()
        self.assertTrue(torch.isfinite(tri.grad).all())

    def test_translation_gradient(self):
        offset=torch.zeros(2,requires_grad=True)
        tri=torch.tensor([[[[1.,-1.],[1.,1.],[2.,0.]]]])
        signed_distance(tri+offset).sum().backward()
        self.assertTrue(torch.allclose(offset.grad,torch.tensor([1.,0.])))


class PatchColourTests(unittest.TestCase):
    def test_patch_weights_favour_its_own_texel_without_changing_uv(self):
        import numpy as np
        from unittest.mock import patch
        import refine_color
        raw=np.full((2,2,3),80,dtype=np.uint8)
        src=torch.tensor([[0.,0.,48.,48.,48.],[0.,0.,112.,112.,112.]])
        weighted=torch.cat([src,torch.tensor([[1.],[1.42]])],1)
        with patch.object(refine_color,"gpu",lambda x: torch.as_tensor(x,dtype=torch.float32)):
            neutral=refine_color.refine(raw,src,passes=10)
            focused=refine_color.refine(raw,weighted,passes=10,robust_floor=2.)
        self.assertTrue(np.all(neutral==80))
        self.assertTrue(np.all(focused[0,0]>80))
        self.assertTrue(np.all(raw==80))


class SurfacePatchTests(unittest.TestCase):
    def setUp(self):
        before=dict(common=88,pixels=91,union=100,iou=.91,rgb_mae=17.3)
        after=dict(common=88,pixels=95,union=100,iou=.95,rgb_mae=17.1)
        self.record=dict(glb="new",samples=120,corrective=dict(parent=dict(hash="old"),
            surface_patch=dict(vertices=55,diameter_px=6.6,footprints=960,samples=480,
                source="old",output="new",crossings=2098,protected=26,background=44,
                visible=587,lost=[],before=before,after=after)))

    def test_require_provenance_and_coverage(self):
        self.assertTrue(valid_surface_patch(self.record))
        for key,bad in dict(output="wrong",source="wrong",lost=[[1,4,0,9]],samples=479,
                            footprints=958,protected=29,background=25,visible=961,
                            diameter_px=8.1,crossings=0,vertices=65).items():
            with self.subTest(key=key):
                row=copy.deepcopy(self.record)
                row["corrective"]["surface_patch"][key]=bad
                self.assertFalse(valid_surface_patch(row))

    def test_regression_in_patch_rejects_global_improvement(self):
        for bad in [dict(iou=.90,pixels=90),dict(rgb_mae=17.4),dict(common=87),
                    dict(iou=.97),dict(rgb_mae=float("nan"))]:
            row=copy.deepcopy(self.record)
            row["corrective"]["surface_patch"]["after"].update(bad)
            self.assertFalse(valid_surface_patch(row))

    def test_older_passes_and_missing_records(self):
        self.assertTrue(valid_surface_patch({"corrective":{}}))
        self.record["corrective"]["surface_patch"]=None
        self.assertFalse(valid_surface_patch(self.record))


if __name__=="__main__":unittest.main()