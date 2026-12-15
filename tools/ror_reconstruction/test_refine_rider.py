import copy
from dataclasses import make_dataclass
import unittest

import numpy as np

from refine_rider import placement,separate
from refine_review import valid_surface_patch


class RiderTests(unittest.TestCase):
    def test_motion_is_local_and_closed(self):
        old=make_dataclass("Skin",["pos"])(pos=np.zeros((45,190,3)))
        out=separate(old)
        self.assertFalse(old.pos.any())
        moving=np.where(np.abs(out.pos).max((0,2))>0)[0].tolist()
        self.assertEqual(moving,[10,46,68,107,112,115,143,160,177])
        self.assertLess(np.linalg.norm(out.pos,axis=2).max(),5.)
        accel=np.roll(out.pos,-1,0)+np.roll(out.pos,1,0)-2*out.pos
        self.assertLess(np.linalg.norm(accel,axis=2).max(),.65)
        np.testing.assert_array_equal(out.pos[24],old.pos[24])

    def test_stationary_measurements(self):
        path=np.tile([[[.1,1.,2.],[3.,5.,4.]]],(45,1,1))
        line,axes,length=placement(path)
        np.testing.assert_allclose(axes.T@axes,np.eye(3),atol=1.e-12)
        np.testing.assert_allclose(line[0]+length*axes[:,0],line[1])
        path[8,1,1]+=1.
        with self.assertRaises(ValueError):placement(path)

    def test_line_must_preserve_source_and_attachment(self):
        common=dict(iou=.8,pixels=8,union=10,common=6,rgb_mae=17.)
        region=dict(radius=.59,before=dict(pixels=100,hits=2,recall=.02,iou=.02,union=100),
                    after=dict(pixels=100,hits=96,recall=.96,iou=.96,union=100))
        rest=dict(maximum_px=.08,contacts=1,edge_min=.84,edge_max=1.18,area_min=.71)
        data=dict(phases=45,views=32,components=4,retained=10,remainder=5,before_contacts=1100,
                  guide_count=9,detail_count=782,target_length=130.,length=128.,radius=.59,
                  rest=rest,cleanup=dict(maximum_px=.8,pairs=2),affected=1400,body_vertices=11945,
                  area_min=.4,after=dict(reversals=0),narrow=region)
        patch=dict(source="a",output="b",footprints=1440,samples=720,vertices=19,crossings=188,lost=[],
                   protected=15,background=71,visible=1654,diameter_px=5.2,radius=6,before=common,after=common,rider=data)
        part=dict(cap_distances_px=[[.2,.3]]*180,pairs=[[0,0,0]]*180,rigid_error_px=.0003,
                  max_pairs=[0,0,0],cap_gap_px=.3)
        candidate=dict(samples=180,glb="b",bones=191,detail=region,feature=part,
                       corrective=dict(surface_patch=patch,parent=dict(hash="a")))
        self.assertTrue(valid_surface_patch(candidate))
        del region["before"]["union"]
        del region["after"]["union"]
        self.assertTrue(valid_surface_patch(candidate))
        region["before"]["iou"]=.01993
        self.assertFalse(valid_surface_patch(candidate))
        region["before"]["iou"]=.02
        for bad in (dict(cap_gap_px=0.),dict(cap_gap_px=1.4,cap_distances_px=[[.35,1.4]]*180),
                    dict(pairs=[[0,1,0]]*180),dict(rigid_error_px=.003),dict(cap_distances_px=[])):
            self.assertFalse(valid_surface_patch(dict(candidate,feature=dict(part,**bad))))
        for bad in (dict(phases=30),dict(remainder=4),dict(after=None),dict(radius=.62),
                    dict(rest=dict(rest,area_min=.01)),dict(area_min=-.2)):
            row=copy.deepcopy(candidate)
            row["corrective"]["surface_patch"]["rider"].update(bad)
            self.assertFalse(valid_surface_patch(row))
        self.assertFalse(valid_surface_patch(dict(candidate,detail=None)))
        patch["lost"]=[[2,3,4,5]]
        self.assertFalse(valid_surface_patch(candidate))


if __name__=="__main__":
    unittest.main()