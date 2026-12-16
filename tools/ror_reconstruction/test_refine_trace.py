"""Short links between visible fragments keep the figure closed and glTF weights unique."""
import unittest

import numpy as np
import trimesh

from refine_fit import Skin
from refine_trace_mesh import join,merge_weights


def sample():
    a=trimesh.creation.icosphere(subdivisions=1,radius=2.)
    b=a.copy().apply_translation([24.,0.,0.])
    mesh=trimesh.util.concatenate([a,b])
    faces=mesh.triangles_center[:,0]
    start=np.argmax(faces[:len(a.faces)])
    end=np.argmin(faces[len(a.faces):])+len(a.faces)
    bones=np.zeros((3,3))
    pos=np.zeros((8,3,3))
    pos[:,1,2]=.3*np.sin(np.arange(8)*np.pi/4)
    pos[:,2,1]=.15*np.cos(np.arange(8)*np.pi/4)
    ids=np.tile([1,2,0,0],(len(mesh.vertices),1))
    w=np.tile([.75,.25,0.,0.],(len(ids),1))
    ids[len(a.vertices):,:2]=[2,1]
    rig=Skin(["Root","One","Two"],[-1,0,0],bones,bones,ids,w,np.tile(np.eye(3),(8,3,1,1)),pos)
    return mesh,rig,np.zeros((4,len(ids),3),np.float32),rig.points(mesh.vertices),[(start,end,.72)]


class TraceTests(unittest.TestCase):
    def test_merge_common_bindings_including_root(self):
        ids=np.array([[7,1,1,7],[0,2,0,0],[4,4,4,4]])
        w=np.tile([.3,.3,.2,.2],(3,1))
        joints,values=merge_weights(ids,w)
        np.testing.assert_array_equal(joints,[[7,1,0,0],[0,2,0,0],[4,0,0,0]])
        np.testing.assert_allclose(values,[[.5,.5,0,0],[.7,.3,0,0],[1,0,0,0]])
        for i,row in enumerate(joints):
            np.testing.assert_allclose(np.bincount(row,values[i],minlength=8),np.bincount(ids[i],w[i],minlength=8))

    def test_surface_and_motion_unchanged_outside_the_link(self):
        source=sample()
        old=source[0]
        body,rig,shape,motion,keep=join(*source)
        self.assertTrue(body.is_volume)
        self.assertEqual(body.body_count,1)
        self.assertEqual((~keep).sum(),2)
        n=len(old.vertices)
        self.assertGreater(len(body.vertices),n)
        np.testing.assert_array_equal(body.vertices[:n],old.vertices)
        np.testing.assert_array_equal(body.faces[:keep.sum()],old.faces[keep])
        np.testing.assert_array_equal(motion[:,:n],source[3])
        np.testing.assert_array_equal(shape[:,:n],source[2])
        self.assertLessEqual(np.linalg.norm(shape,axis=-1).max(),.971)
        self.assertTrue(np.allclose(rig.weights.sum(1),1.))
        for joints,w in zip(rig.ids[n:],rig.weights[n:]):
            self.assertEqual(np.count_nonzero(w),len(np.unique(joints[w>0.])))

    def test_do_not_share_anchor_faces(self):
        mesh,rig,shape,points,links=sample()
        with self.assertRaisesRegex(ValueError,"Shared end"):
            join(mesh,rig,shape,points,links*2)


if __name__=="__main__":
    unittest.main()