"""Visible material points, measured motion and background penalties."""
import unittest
import numpy as np
from refine_action_driver import barycentric,head_region
from refine_action_driver_check import posed,residuals
from refine_action_driver_exact import face_hits
from refine_action_track import ROTATION_SCALE


class DriverTests(unittest.TestCase):
    def test_head_probe_limits(self):
        points=np.array([[-3.,31.,198.],[0.,31.,150.],[0.,108.,201.],[-52.,38.,186.]])
        for name in ("chariot","scythed_chariot","chariot_archer"):
            np.testing.assert_array_equal(head_region(name,points),[True,False,False,False])

    def test_face_lookup_preserves_both_sides_of_common_edge(self):
        points=np.array([[1.,2.,0.],[5.,2.,0.],[1.,6.,0.],[5.,6.,0.]],np.float32)
        faces=np.array([[0,1,2],[3,1,2],[1,1,2]],int)
        np.testing.assert_array_equal(face_hits(points,faces,3,4),faces[:2])
        np.testing.assert_array_equal(face_hits(points,faces,2,3),faces[:1])
        self.assertEqual(len(face_hits(points,faces,6,6)),0)

    def test_interpolate_material_coordinates_both_windings(self):
        uv=np.array([[[1.,2.],[5.,2.],[1.,6.]],[[1.,6.],[5.,2.],[1.,2.]]])
        weights=barycentric(np.array([[2.,4.],[2.,4.]]),uv)
        np.testing.assert_allclose(weights,[[.25,.25,.5],[.5,.25,.25]])
        next_pose=np.dstack([uv+1.,np.array([[2.,3.,5.],[5.,3.,2.]])])
        np.testing.assert_allclose((weights[:,:,None]*next_pose).sum(1),[[3.,5.,3.75],[3.,5.,3.75]])

    def test_discard_degenerate_face(self):
        with self.assertRaises(ValueError):
            barycentric(np.zeros((1,2)),np.zeros((1,3,2)))

    def test_rotated_around_driver_not_world_origin(self):
        pose=np.array([2.,-3.,1.,0.,0.,np.pi*.5*ROTATION_SCALE])
        pts=np.array([[4.,4.,5.],[3.,4.,5.]])
        np.testing.assert_allclose(posed(pts,pose,np.array([3.,4.,5.])),[[5.,2.,6.],[5.,1.,6.]])

    def test_held_colour_error_has_bounded_influence(self):
        clip=np.zeros((2,4,4,4),np.uint8)
        clip[1,2,1]=[240,240,240,255]
        clip[1,2,2]=[200,200,200,255]
        uv=np.array([[1.,2.],[1.5,2.],[1.,2.],[9.,2.]])
        rgb=np.array([[0,0,0],[210,210,210],[0,0,0],[0,0,0]])
        out=residuals(rgb,clip,np.array([1,1,0,1]),uv)
        np.testing.assert_allclose(out,[90.,10.,90.,90.])


if __name__=="__main__":
    unittest.main()