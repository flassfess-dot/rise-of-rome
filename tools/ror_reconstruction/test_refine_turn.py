import copy
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.distance import pdist

from refine_turn import subtree,turns
from refine_review import valid_surface_patch


class TurnTests(unittest.TestCase):
    def test_isometry(self):
        points=np.array([[0.,0.,0.],[8.,2.,.5],[10.,2.,-.3],[11.,-2.,.3]])
        for cloud in (points,points[:,[1,2,0]]):
            for delta,center,vector in list(turns(cloud))[::57]:
                self.assertTrue(np.allclose(pdist(cloud),pdist(cloud+delta)))
                self.assertLessEqual(np.linalg.norm(vector),.24)
                self.assertLessEqual(np.linalg.norm(delta,axis=1).max(),2.25)

    def test_never_move_shared_joints(self):
        rig=SimpleNamespace(parents=[-1,0,1,0],ids=np.array([[1,2],[2,1],[3,0]]),
                            weights=np.array([[.9,.1],[.8,.2],[1.,0.]]))
        self.assertEqual(subtree(rig,[0,1])[0],1)
        with self.assertRaises(ValueError):subtree(rig,[0])
        rig.parents[3]=2
        with self.assertRaises(ValueError):subtree(rig,[0,1])

    def test_orientation_requires_rest_bounds_and_preserved_shells(self):
        rest=dict(contacts=2,maximum_px=.056,area_min=.77,edge_min=.96,edge_max=1.14)
        shift=dict(joint=4,acceleration_px=.4,maximum_px=.91)
        turn=dict(rest=rest,translation=shift,area_min=.99,edge_min=.998,edge_max=1.002,
                  tested=2448,passed=334,maximum_px=1.35,components=3,frozen=True)
        measured=dict(common=90,pixels=95,union=100,iou=.95,rgb_mae=17.1)
        patch=dict(vertices=36,diameter_px=19.9,radius=13,footprints=960,samples=480,
                   source="old",output="new",crossings=4194,protected=3,background=82,
                   visible=6434,lost=[],before=measured,after=measured,joint=4,orientation=turn)
        rec=dict(glb="new",samples=120,topology=dict(component_vertices=[40000,36,29]),
                 corrective=dict(parent=dict(hash="old"),surface_patch=patch))
        self.assertTrue(valid_surface_patch(rec))
        for bad in [dict(components=4),dict(frozen=False),dict(maximum_px=3.),
                    dict(rest=dict(rest,area_min=.42)),dict(translation=dict(shift,maximum_px=1.1)),
                    dict(edge_max=1.02),dict(edge_min=.98)]:
            row=copy.deepcopy(rec)
            row["corrective"]["surface_patch"]["orientation"].update(bad)
            self.assertFalse(valid_surface_patch(row))


if __name__=="__main__":unittest.main()