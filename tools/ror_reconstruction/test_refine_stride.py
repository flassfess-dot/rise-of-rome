import copy
from dataclasses import replace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from refine_fit import Skin
from refine_stride import leg_axes,smooth_leg
from refine_review import valid_stride


class StrideTests(unittest.TestCase):
    def rig(self):
        names=["Root","Thigh.L","Shin.L","Foot.L"]
        joints=np.array([[0.,0.,0.],[0.,0.,2.],[0.,0.,1.],[0.,0.,0.]])
        world=np.tile(np.eye(3),(16,4,1,1))
        p=np.tile(joints,(16,1,1))
        angles=np.r_[np.full(8,-42.),np.full(8,42.)]
        world[:,2]=Rotation.from_euler("x",angles,degrees=True).as_matrix()
        world[:,1]=Rotation.from_euler("x",-angles,degrees=True).as_matrix()
        p[:,3,0]=np.sin(np.arange(16)*np.pi/8)
        for j in (2,1):p[:,j]=p[:,j+1]+world[:,j,:,2]
        return Skin(names,[-1,0,1,2],joints,joints,None,None,world,p)

    def test_locked_ankle_and_cyclic_filter(self):
        rig=self.rig()
        new,record=smooth_leg(rig,"L",1.)
        self.assertAlmostEqual(record["before_deg"],168.)
        self.assertLess(record["after_deg"],90.)
        for k in (0,3):
            np.testing.assert_array_equal(new.world[:,k],rig.world[:,k])
            np.testing.assert_array_equal(new.pos[:,k],rig.pos[:,k])
        for j in (1,2):
            np.testing.assert_allclose(np.linalg.norm(new.pos[:,j]-new.pos[:,j+1],axis=1),1.)
        rolled=replace(rig,world=np.roll(rig.world,3,axis=0),pos=np.roll(rig.pos,3,axis=0))
        result,_=smooth_leg(rolled,"L",1.)
        np.testing.assert_allclose(result.pos,np.roll(new.pos,3,axis=0))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):leg_axes(np.zeros(3))
        with self.assertRaises(ValueError):leg_axes(np.array([1.,0.,0.]))
        with self.assertRaises(ValueError):smooth_leg(self.rig(),"L",6.)
        with self.assertRaises(ValueError):smooth_leg(self.rig(),"Q",1.)
        with self.assertRaises(ValueError):smooth_leg(replace(self.rig(),parents=[-1,0,0,2]),"L",1.)

    def test_stride_rejection(self):
        baseline=dict(strain=.04,compression=.11,stretch=4.,reversals=15)
        improved=dict(strain=.02,compression=.2,stretch=2.,reversals=0)
        arm=dict(before=baseline,after=improved,area_min=.57,rest_px=.13,
                 affected=35,max_weight_change=.04,offset=[-4.1,.1,-.2])
        s=dict(before=baseline,after=improved,arm=arm,side="L",leg=[1,2,3],joint=4,
               sigma=1.,length_error=.000001,foot_error=0.,before_deg=167.,after_deg=72.,
               hidden=4,diameter_px=1.5,visible=0,background=0,views=960,samples=480,
               hidden_contacts=10,contacts=120,body_vertices=1100,affected=113,adjustment=.17,
               source="old",output="new")
        row=dict(samples=120,keys=960,bones=5,glb="new",corrective=dict(parent=dict(hash="old"),stride=s))
        self.assertTrue(valid_stride(row))
        for bad in [dict(foot_error=.1),dict(visible=1),dict(output="other"),dict(after_deg=150.),
                    dict(samples=240),dict(arm=dict(arm,area_min=.42)),dict(hidden_contacts=0),
                    dict(after=dict(improved,reversals=1)),dict(leg=[1,2,4]),dict(after=None)]:
            check=copy.deepcopy(row)
            check["corrective"]["stride"].update(bad)
            self.assertFalse(valid_stride(check))


if __name__=="__main__":unittest.main()