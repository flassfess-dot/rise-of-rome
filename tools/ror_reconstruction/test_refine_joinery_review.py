"""An original source pixel recovered and a removed excess are different events."""
import unittest
from PIL import Image
import numpy as np

from refine_joinery_review import measure,crop


def pattern(s):
    image=Image.new("RGBA",(len(s),1))
    for j,c in enumerate(s):
        image.putpixel((j,0),(255,145,32,int(c)*255))
    return image


class RegisteredViews(unittest.TestCase):
    def test_no_double_counting(self):
        x,y,z=map(pattern,["11110000","01100110","10101010"])
        self.assertEqual(measure([x,y,z]),[1,1,1,1])
        self.assertEqual(measure([x,y,y]),[0,0,0,0])
        self.assertEqual(measure([x,y,x]),[2,0,2,0])

    def test_box_never_changes_with_phase(self):
        x,y,z=map(pattern,["00100","01000","00001"])
        box,dims=crop([[x,x,y],[x,y,z]])
        self.assertEqual(box,(-3,-4,9,5))
        self.assertLessEqual(dims[0],605)
        self.assertLessEqual(dims[1],374)


if __name__=="__main__":
    unittest.main()