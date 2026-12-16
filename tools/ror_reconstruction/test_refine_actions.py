"""Cross-action regressions for recording identity, binary time, visibility and rigid poses."""
from pathlib import Path
import struct
import unittest

import numpy as np
from PIL import Image

from night_source import Unit,graphic_record
from refine_actions import resolve,recording,status
from refine_action_coverage import neighbours
from refine_action_export import curves
from refine_action_fusion import evidence,observations
from refine_action_retime import overwrite,times
from refine_action_silhouette import excess,summarize
from refine_action_track import accepted,compare_end,ROTATION_SCALE
from rig_gltf import TO_GLTF
from scipy.spatial.transform import Rotation
from sprites import decode_frame


class ClipTests(unittest.TestCase):
    def test_numeric_fields_keep_original_bytes(self):
        path=Path("u_all_priest_idleA_x4.SLP")
        record=b"u_all_priest_idleA_<x#>"+bytes(25)+struct.pack("<HHff",45,32,1.,.05)
        n,views,_,dt=graphic_record(path,record,record.lower())
        self.assertEqual((n,views),(45,32))
        self.assertAlmostEqual(dt,.05)
        self.assertNotEqual(graphic_record(path,record.lower(),record.lower())[-1],dt)

    def test_exact_identity(self):
        names=["chariot","chariot_archer","villager_miner","villager_miner_carry_gold","catapult","trireme"]
        units={n:Unit(n,"test",Path("u_all_"+n+"_walkA_x4.SLP"),45,20.) for n in names}
        self.assertEqual(resolve("u_all_chariot_archer_attackA_x4",units),("chariot_archer","attack","a"))
        self.assertEqual(resolve("u_all_villager_miner_carry_gold_walkA_x4",units)[0],"villager_miner_carry_gold")
        self.assertIsNone(resolve("u_all_catapult_trireme_x4",units))
        self.assertIsNone(resolve("u_all_trireme_reflection_x4",units))
        self.assertIsNone(resolve("a_all_chariot_idleA_x4",units))
        row=dict(name="chariot",action="idle",state="registered")
        self.assertIs(recording([row,dict(row,state="unlisted")],"chariot","idle"),row)
        with self.assertRaises(ValueError):recording([row,row],"chariot","idle")

    def test_sheet_layout(self):
        self.assertEqual(status("idle",(30,32,50.),961,True),"align")
        self.assertEqual(status("decay",(1,32,None),32,True),"registered")
        self.assertEqual(status("decay",(1,32,None),30,True),"layout")
        self.assertEqual(status("attack",(30,32,None),960,True),"timing")
        self.assertEqual(status("walk",None,960,True),"unlisted")
        self.assertEqual(status("walk",(45,32,25.),1440,False),"format")

    def test_decay_payload_and_end_pose(self):
        ref=np.tile(np.arange(256,dtype=np.uint8)[:,None],(1,4))
        for version,line in [(b"4.1X",bytes([8,31,76,25,11,39,7,92,15])),
                             (b"4.0X",bytes([8,76,11,39,92,15]))]:
            frame=version+bytes(28)+struct.pack("<4I4i",64,68,0,65536,4,1,1,1)
            data=frame+struct.pack("<IHH",72,0,0)+line
            im,x,y=decode_frame(data,32,ref,ref,1)
            np.testing.assert_array_equal(np.array(im)[0,:,0],[76,11,92,92])
            self.assertTrue(compare_end((im,x,y),(im.copy(),x,y)))
            self.assertFalse(compare_end((im,x,y),(im,x+1,y)))
            self.assertFalse(compare_end((im,x,y),(Image.new("RGBA",im.size),x,y)))

    def test_timing_keeps_key_values(self):
        tree=dict(animations=[dict(samplers=[dict(input=0,output=1)])],
                  accessors=[dict(count=3,type="SCALAR",componentType=5126,bufferView=i) for i in [0,1]],
                  bufferViews=[dict(byteOffset=12*i,byteLength=12) for i in [0,1]])
        buf=bytearray(struct.pack("<6f",0.,.04,.08,17.,16.,12.))
        old=buf[12:]
        overwrite(tree,buf,.1)
        np.testing.assert_allclose(times(tree,buf)[0],[0.,.05,.1])
        self.assertEqual(buf[12:],old)
        tree["animations"][0]["samplers"][0]["output"]=0
        with self.assertRaises(ValueError):overwrite(tree,buf,.2)


class MotionTests(unittest.TestCase):
    def test_background_excess(self):
        target=np.array([[False,True],[True,True]])
        small=np.array([[False,True],[False,False]])
        self.assertEqual(excess(small,target),(0,1))
        self.assertEqual(excess(~small,target),(1,3))
        with self.assertRaises(ValueError):excess(small,target[:1])
        with self.assertRaises(ValueError):excess(small&~small,target)
        rows=np.array([[1,4,0,3],[1,4,1,2],[1,3,2,6]])
        stats=summarize(rows)
        self.assertEqual((stats["better"],stats["worse"],stats["frames"]),(1,1,3))
        self.assertAlmostEqual(stats["before"],stats["after"])

    def test_pose_closure_and_pivot(self):
        p=np.array([[0.,0.,0.,0.,0.,0.],[2.,-3.,4.,0.,0.,ROTATION_SCALE*np.pi/2]])
        pivot=np.array([0.,53.,45.])
        for act,loop in [("walk",True),("idle",True),("attack",False),("death",False)]:
            times_,t,q=curves(p,act,25.,pivot,.011)
            np.testing.assert_allclose(times_.ravel(),[0.,.025,.05])
            expected=0 if loop else 1
            np.testing.assert_allclose(q[-1],q[expected])
            np.testing.assert_allclose(t[-1],t[expected])
            r=Rotation.from_quat(q[1])
            actual=TO_GLTF.T@(r.apply(TO_GLTF@pivot*.011)+t[1])
            np.testing.assert_allclose(actual/.011,pivot+p[1,:3])

    def test_no_resume_on_accidental_late_match(self):
        data=np.zeros((8,3))
        data[:,2]=.87
        self.assertEqual(accepted(data),8)
        data[4,2]=.32
        self.assertEqual(accepted(data),4)

    def test_uv_footprint_and_duplicate_views(self):
        uv=np.array([[.25,.25],[.5,.5],[1.,1.],[1.,1.]])
        mask=neighbours(uv[[0]],5)
        self.assertEqual(mask.sum(),4)
        self.assertTrue(mask[2,2])
        result=evidence(uv,np.array([45,0,0,0]),np.array([False,True,True,True]),np.full((5,5),2))
        self.assertEqual((result["distinct"],result["uncovered"]),(2,1))

    def test_exclude_unseen_without_independent_action(self):
        row=[4,60,30,0,60,86,88,84,12,16,19,1,12,16,19,1,85,84,88,1,85,85,88,1]
        data=np.tile(np.array(row,float),(3,1))
        data[1,-1]=.05
        loc=np.array([[.2,.3],[.2,.4],[-1.,-1.]])
        _,single,_,use,extra=observations(data,loc)
        self.assertFalse(single.any())
        np.testing.assert_array_equal(extra,[True,False,False])
        np.testing.assert_array_equal(use,extra)


if __name__=="__main__":
    unittest.main()