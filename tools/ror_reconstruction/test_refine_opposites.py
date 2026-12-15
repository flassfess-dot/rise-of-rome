"""Original opposite-view audit keeps source phases and hotspot alignment."""
import unittest
from types import SimpleNamespace
import numpy as np
from PIL import Image

from refine_opposites import support,bounds,summarize


class OppositeTests(unittest.TestCase):
    def strips(self):
        data=np.zeros((32,6,24),bool)
        data[:16,:,4:16]=True
        data[16:]=data[:16,:,::-1]
        return data

    def test_horizontal_reflection_and_one_pixel_tolerance(self):
        a=self.strips()
        self.assertEqual(summarize(bounds(a))["maximum"],0)
        a[19,1,7]=True
        res=summarize(bounds(a))
        self.assertEqual((res["maximum"],res["over1"],res["pairs"]),(1,0,96))
        a[20,2,20:24]=True
        res=summarize(bounds(a))
        self.assertEqual((res["maximum"],res["over1"],res["over3"]),(4,1,1))
        self.assertEqual((res["view"],res["phase"],res["edge"]),(4,2,0))
        self.assertEqual(res["coords"],[[4,15],[0,15]])

    def test_each_time_and_direction_used_once(self):
        calls=[]
        def frame(d,p):
            calls.append((d,p))
            image=Image.new("RGBA",(8,8))
            image.putpixel((1,1),(255,255,255,127))
            image.putpixel((2 if d<16 else 5,6),(255,255,255,128))
            return image
        seq=SimpleNamespace(period=4,frame=frame,orbit=SimpleNamespace(canvas_size=8,anchor=(3.5,4.5)))
        x=support(seq)
        self.assertEqual(len(set(calls)),32*seq.period)
        self.assertEqual(x.sum(),32*seq.period)
        self.assertEqual(summarize(bounds(x))["maximum"],0)
        seq.orbit.anchor=(4,4.5)
        with self.assertRaises(ValueError):support(seq)

    def test_missing_direction_and_empty_phase_are_rejected(self):
        a=self.strips()
        with self.assertRaises(ValueError):bounds(a[:31])
        a[0,4]=False
        with self.assertRaises(ValueError):bounds(a)


if __name__=="__main__":
    unittest.main()