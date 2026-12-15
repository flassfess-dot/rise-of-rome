import unittest
from types import SimpleNamespace
import numpy as np

from refine_consistency import conflicts
from refine_rim_review import focus


class SourceCheckTests(unittest.TestCase):
    def test_pixel_footprint_needs_orthonormal_cameras(self):
        cameras=np.tile(np.eye(3,4),(32,1,1))
        cameras[17,1,1]=1.01
        masks=np.zeros((32,8,8),bool)
        masks[0,4,4]=True
        with self.assertRaises(ValueError):conflicts(None,cameras,masks,[0],20,footprint=True)

    def test_oblique_camera_selects_nearer_rim(self):
        def basis(d,angle):
            a=np.radians(11.25*d)
            return np.array([[np.sin(a),-np.cos(a),0.],[-np.cos(a)*.5,-np.sin(a)*.5,-np.sqrt(.75)],
                             [-np.cos(a)*np.sqrt(.75),-np.sin(a)*np.sqrt(.75),.5]])
        camera=SimpleNamespace(basis=basis,anchor=[255.5,255.5])
        for d in (0,1,15,16,30,31):
            x0,y0,x1,y1=focus("chariot_archer",camera,d)
            positions=np.array([[65,77,45],[-65,77,45]])@basis(d,30).T
            near=positions[positions[:,2].argmax()]
            self.assertEqual(x1-x0,y1-y0)
            np.testing.assert_allclose([(x0+x1)/2,(y0+y1)/2],near[:2]+camera.anchor,atol=.50001)


if __name__=="__main__":unittest.main()