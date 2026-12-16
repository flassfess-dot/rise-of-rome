"""Regression tests for the publication criteria and the display order of source phases."""
import unittest
import numpy as np
from refine_silhouette_evidence import extent
from refine_silhouette_publish import accept,aggregate,evaluate


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.data=np.zeros((32,45,2,3))
        self.data[:,:,0]=[.98,.97,18.]
        self.data[:,:,1]=[.995,.98,17.]

    def test_small_loss_invalidates_a_global_gain(self):
        self.data[0,6,1,0]=.979999
        report=evaluate(self.data)
        self.assertEqual(accept(report),"silhouette")
        self.assertEqual(report["better"],1439)
        self.assertEqual(report["worse"],1)
        self.assertEqual(report["after"]["phase"],7)
        self.assertEqual(report["after"]["view"],0)

    def test_incomplete_or_corrupt(self):
        for bad in (self.data[:-1],self.data[:,:,:1],self.data*np.nan):
            with self.assertRaises(ValueError):evaluate(bad)

    def test_colour_gate_and_summary(self):
        self.data[:,:,1,2]=18.001
        self.assertEqual(accept(evaluate(self.data)),"colour")
        self.data[:,:,1,2]=17.8
        self.data[1,2,1,2]=20.
        report=evaluate(self.data)
        self.assertEqual(accept(report),"accepted")
        self.assertEqual(report["better_rgb"],1439)
        batch=aggregate(dict(test=dict(frames=1440,summary=report,samples=5760,imported=720)))
        self.assertEqual(batch["after"]["every"],1)
        self.assertEqual(batch["after"]["above"],1440)
        self.assertEqual(batch["before"]["above"],0)

    def test_projection_centres(self):
        a=np.zeros((12,15),bool)
        a[5,3]=a[1,12]=1
        self.assertEqual(extent(a),9)
        with self.assertRaises(ValueError):extent(np.zeros_like(a))


if __name__=="__main__":
    unittest.main()