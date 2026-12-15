import copy
from types import SimpleNamespace
import unittest

from refine_fold import curve
from refine_review import valid_surface_patch


class FoldTests(unittest.TestCase):
    def test_patch_only_control_and_bounded_vector(self):
        rig=SimpleNamespace(names=["Root","Surface.Patch.038","Surface.Patch.039","Foot.L"],
                            parents=[-1,0,1,0])
        for request in ([1.,0,0,1.],[2.5,0,0,1.],[3.,1.,0,0],[2.,4.,0,0]):
            with self.assertRaises(ValueError):curve(rig,request,[])

    def test_no_silhouette_credit_only_for_the_tiny_crossing_shell(self):
        before=dict(compression=.15,stretch=2.03,strain=.026,reversals=0)
        after=dict(compression=.24,stretch=2.02,strain=.024,reversals=0)
        fold=dict(contacts=1987,affected=197,body_vertices=11986,maximum_px=1.25,rest_px=.073,
                  moved_px=1.06,area_min=.51,acceleration_px=.355,before=before,after=after)
        measured=dict(common=90,pixels=95,union=100,iou=.95,rgb_mae=17.1)
        patch=dict(vertices=6,diameter_px=3.5,radius=6,footprints=1920,samples=960,
                   source="old",output="new",crossings=14,protected=0,background=12,
                   visible=101,lost=[],before=measured,after=measured,joint=1,fold=fold)
        rec=dict(glb="new",samples=240,corrective=dict(parent=dict(hash="old"),surface_patch=patch))
        self.assertTrue(valid_surface_patch(rec))
        for bad in [dict(vertices=9),dict(background=0),dict(protected=2),dict(fold=None),
                    dict(fold=dict(fold,after=dict(after,reversals=1))),
                    dict(fold=dict(fold,after=dict(after,strain=.03))),
                    dict(fold=dict(fold,after=dict(after,compression=.12))),
                    dict(fold=dict(fold,after=dict(after,stretch=2.04))),
                    dict(fold=dict(fold,area_min=-1.2)),dict(fold=dict(fold,moved_px=3.))]:
            row=copy.deepcopy(rec)
            row["corrective"]["surface_patch"].update(bad)
            self.assertFalse(valid_surface_patch(row))
        del patch["fold"]
        self.assertFalse(valid_surface_patch(rec))


if __name__=="__main__":unittest.main()