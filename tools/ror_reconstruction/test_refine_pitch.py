from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from refine_impact import split_rigid
from refine_pitch_glb import carry,local_transform,orientation,channel_ids
from refine_pitch_fit import confirm,lip,target_weights
from refine_pitch_wall import wall
from refine_silhouette_review import directions
from rig_gltf import TO_GLTF
from refine_pitch_publish import admit
from refine_pitch_tune import side_profile,tune


class PitchTests(unittest.TestCase):
    def test_move_parent_and_axle_independently(self):
        rand=np.random.default_rng(16)
        n=5
        a=np.linspace(-.025,.018,n)
        m,r=Rotation.random(n*2,random_state=rand).as_matrix().reshape(2,n,3,3)
        p,t=rand.normal(size=(2,n,3))
        center=rand.normal(size=(1,3))
        s,k=local_transform(m,p,r,t,center,a)
        origin=t+(r@p[...,None])[...,0]
        new=t+(r@k[...,None])[...,0]
        q=TO_GLTF@orientation(a)@TO_GLTF.T
        np.testing.assert_allclose(r@s,q@r@m,atol=1.e-10)
        np.testing.assert_allclose(new,center+(q@(origin-center)[...,None])[...,0],atol=1.e-10)
        axle=np.broadcast_to(center,(n,3))+np.arange(n)[:,None]*[1.,0.,0.]
        np.testing.assert_allclose(carry(m,axle,center,a)[1],axle,atol=1.e-10)

    def test_channel_alias_rejected(self):
        clip={"channels":[],"samplers":[]}
        data=dict(nodes=[dict(name="Root",children=[1]),dict(name="Detail.Frame")],
                  animations=[clip],skins=[dict(joints=[0,1])])
        for node in range(2):
            for path in ["translation","rotation"]:
                j=len(clip["samplers"])
                clip["samplers"].append(dict(output=4+j))
                clip["channels"].append(dict(sampler=j,target=dict(node=node,path=path)))
        self.assertEqual(channel_ids(data)[0],dict(translation=6,rotation=7))
        clip["samplers"][1]["output"]=6
        with self.assertRaises(ValueError):channel_ids(data)

    def test_prove_separation_in_the_face_plane(self):
        m=SimpleNamespace(vertices=np.array([[0.,0.,0.],[1,0,0],[0,1,0],[.7,.7,0],[1,.7,0],[.7,1,0]]),
                          faces=np.arange(6).reshape(2,3))
        sk=SimpleNamespace(ids=np.zeros((6,1),int),weights=np.ones((6,1)))
        shape=np.zeros((2,6,3))
        hits=np.array([[5,1,0],[7,0,1]])
        extra,times=split_rigid(m,sk,shape,hits,np.arange(6))
        self.assertEqual(times,[5,7])
        self.assertEqual(len(extra),0)
        for t in [.5,.4]:
            m.vertices[3,:2]=t
            with self.assertRaises(ValueError):split_rigid(m,sk,shape,hits,np.arange(6))

    def test_dynamic_gap_requires_all_substeps_and_a_blender_replay(self):
        m=SimpleNamespace(vertices=np.array([[0.,0.,0.],[1,0,0],[0,1,0],[.7,.7,0],[1,.7,0],[.7,1,0]]),
                          faces=np.arange(6).reshape(2,3))
        sk=SimpleNamespace(parents=[-1,0],joints=np.zeros((2,3)),pos=np.zeros((8,2,3)),
                           world=np.tile(np.eye(3),(8,2,1,1)),
                           ids=np.zeros((6,1),int),weights=np.ones((6,1)))
        shape=np.zeros((4,6,3))
        hits=np.array([[0,1,0],[1023,0,1]])
        extra,times,proof=confirm(m,sk,shape,hits,1)
        self.assertEqual(times,[0,1023])
        self.assertEqual(len(extra),0)
        self.assertEqual(proof["local"],34)
        self.assertGreater(proof["minimum"],.2)
        # A non-zero correction bringing both faces into real contact must
        # veto the result even if the rest pose would have passed.
        shape[:,3,:2]=-.3
        extra,times,proof=confirm(m,sk,shape,hits,1)
        np.testing.assert_array_equal(extra,hits)
        self.assertEqual(times,[])
        self.assertEqual(proof["count"],0)

    def test_pole_and_shoulder_follow_different_endpoints(self):
        tags=np.array(["Hitch","Hitch","Hitch","Drawbar","Driver","Driver","Driver","Wheel.L"])
        v=np.zeros((8,3))
        v[:3,1]=[-11,11,45]
        v[4:7,2]=[60,90,120]
        w=np.ones(8)
        w[-1]=0.
        np.testing.assert_allclose(target_weights(v,tags,w,70.,110.),[0,.5,1,0,1,.5,0,0])

    def test_lip_pair_and_seat(self):
        v=np.zeros((71,16,3))
        v[:,:,0]=np.arange(-35,36)[:,None]
        v[:,:,2]=np.r_[np.arange(54.,58.),np.arange(133.,137.),np.arange(136.,132.,-1.),np.arange(57.,53.,-1.)]
        flat=v.reshape(-1,3)
        h,sign=wall(flat)
        self.assertTrue(np.all(h[flat[:,2]<=57.]==0.))
        off=lip(flat).reshape(v.shape)
        np.testing.assert_allclose(off,off[::-1])
        np.testing.assert_allclose(off[8,4:12,2],-.38)
        np.testing.assert_allclose(off[:,:,:2],0.)
        np.testing.assert_allclose(off[35],0.)
        self.assertEqual(sign[0,0],-1.)
        self.assertEqual(sign[-1,0],1.)

    def test_still_wall_is_symmetric_and_time_independent(self):
        v=np.zeros((71,26,3))
        v[:,:,0]=np.arange(-35.,36.)[:,None]
        v[:,:,2]=np.tile(np.arange(51.,116.,5.),2)
        q=np.zeros((3,71*26,3),np.float32)
        d=side_profile(v.reshape(-1,3),q).reshape(3,71,26,3)
        np.testing.assert_array_equal(d[0],d[2])
        np.testing.assert_allclose(d[0],d[0,::-1]*[-1.,1.,1.])
        np.testing.assert_array_equal(d[:,:,0],0.)
        q[1,30,1]=.5
        with self.assertRaises(ValueError):side_profile(v.reshape(-1,3),q)

    def test_rotation_correction_wraps_smoothly(self):
        delta=tune(np.zeros(45))
        self.assertLess(float(np.max(abs(delta))),.0021)
        self.assertLess(abs(delta[-1]-delta[0]),1.e-10)
        self.assertLess(float(abs(np.roll(delta,1)+np.roll(delta,-1)-2*delta).max()),.0014)
        with self.assertRaises(ValueError):tune(np.zeros(44))

    def test_no_silhouette_or_mean_colour_tradeoff(self):
        case=dict(before=dict(mean=.94,mae=18.),after=dict(mean=.95,mae=17.),worse=0)
        self.assertTrue(admit(case))
        self.assertFalse(admit(dict(case,worse=1)))
        self.assertFalse(admit(dict(case,after=dict(mean=.95,mae=18.))))
        self.assertFalse(admit(dict(case,after=dict(mean=.93,mae=16.))))

    def test_worst_drop_and_wraparound(self):
        a=np.ones((32,45,2,3))
        a[0,2,:,:]=.5
        a[15,9,1,0]=.6
        self.assertEqual(directions(a,True)[:6],[0,31,1,15,14,16])
        self.assertNotIn(15,directions(a,False))