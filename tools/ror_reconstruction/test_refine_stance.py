"""A change in stance must preserve the rest of the carriage, the rig and UV neighbours."""
import unittest
from unittest.mock import patch

import numpy as np
import trimesh

from refine_stance import stance,bootprints,validate_stance
from refine_stance_paint import margins,audit_texture,occlusion,pick_samples
from refine_stance_review import errors
from refine_crew import crew
from refine_opening_uv import charts


class StanceTests(unittest.TestCase):
    def feet(self):
        a=np.arange(20)*np.pi/10.
        u,v=5.25*np.cos(a),10.7*np.sin(a)
        return np.vstack([np.column_stack([x+u,y+v+.18*u,np.full(20,57.58)])
                          for x,y in [(-15.8,40.056),(5.8,48.344)]])

    def test_registered_centres_and_locked_upper_body(self):
        parts=self.feet()
        points=np.vstack([parts,[4.,45.,98.],[-5.,37.,114.],[-90.,29.,169.],
                          [79.,-38.,97.],[2.,48.,57.4],[2.,38.,87.],[3.,10.,101.]])
        tags=np.array(["Driver"]*44+["Deck","Body","Driver"])
        before=points.copy()
        after=stance(points,tags)
        np.testing.assert_array_equal(before,points)
        np.testing.assert_array_equal(after[41:],points[41:])
        np.testing.assert_array_equal(after[:40,2],points[:40,2])
        rear,front=bootprints(after,np.arange(len(points))<40)
        np.testing.assert_allclose(rear.mean(0),[-17.4,58.6,57.58])
        np.testing.assert_allclose(front.mean(0),[4.9,37.6,57.58])
        self.assertLess(float(np.cov(front[:,0],front[:,1])[0,1]),0.)
        self.assertGreater(float(np.cov(rear[:,0],rear[:,1])[0,1]),0.)
        self.assertFalse(np.array_equal(after[40],points[40]))

    def test_reject_raised_heel_or_pulled_deck(self):
        v=np.vstack([self.feet(),[0.,30.,57.4]])
        tags=np.array(["Driver"]*40+["Deck"])
        # The footprint safeguards precede the checks on edge lengths and normals.
        for i in (0,40):
            w=stance(v,tags)
            w[i,2]+=.01
            def cloud(x):
                return trimesh.Trimesh(x,[[0,1,2]],process=False)
            with self.assertRaisesRegex(ValueError,"sole lifted"):
                validate_stance(cloud(v),cloud(w),tags,tags=="Driver")

    def test_shadows_move_with_both_bootprints(self):
        before=self.feet()
        feet=bootprints(stance(before,np.repeat("Driver",40)),np.ones(40,bool))
        values=occlusion(np.array([-17.4,4.9,-17.4]),np.array([58.6,37.6,37.]),feet)
        self.assertAlmostEqual(values[0],values[1])
        self.assertLess(values[0],.2)
        self.assertGreater(values[2],.80)

    def test_common_pixel_support_excludes_background_and_crop_exterior(self):
        images=np.full((3,118,108,4),255,np.uint8)
        images[1:,14:104,17:91,:3]=np.array([[[[209]]],[[[234]]]],np.uint8)
        images[2,14:24,17:20,3]=0
        images[1,14:24,17:20,:3]=0
        values,count=errors(images)
        self.assertEqual(count,74*90-30)
        np.testing.assert_array_equal(values,[46.,21.])
        images[0,:,:,3]=0
        with self.assertRaisesRegex(ValueError,"registered crop"):
            errors(images)

    def high_stance(self,team):
        a=np.arange(20)*np.pi/10.
        z=52.98 if team else 53.58
        rings=[]
        for x,y in [(-13.8,82.2 if team else 78.2),(7.8,56.2 if team else 48.2)]:
            for h in np.linspace(z,90.,12):
                rings.append(np.column_stack([x+5.25*np.cos(a),y+10.7*np.sin(a),np.full(20,h)]))
        v=np.vstack([*rings,[3.,48.,114.],[1.,59.,92.],[5.,53.,z-.18]])
        return v,np.array(["Driver"]*481+["Body","Deck"])

    def test_high_bodies_have_their_own_support_and_gap(self):
        for name,team in [("chariot",False),("scythed_chariot",True)]:
            v,tags=self.high_stance(team)
            sole=v[:,2]==v[0,2]
            w=crew(v,tags,name)
            near,far=bootprints(w,sole)
            self.assertEqual(len(far),20)
            np.testing.assert_array_equal(w[-3:],v[-3:])
            np.testing.assert_allclose(w[sole,2]-v[-1,2],.18)
            np.testing.assert_allclose(near.mean(0)[:2],[-16.,87. if team else 86.])
            np.testing.assert_allclose(far.mean(0)[:2],[2.65,53.3 if team else 52.])
            self.assertLess(float(np.cov(far[:,0],far[:,1])[0,1]),0.)
            self.assertGreater(float(np.cov(near[:,0],near[:,1])[0,1]),0.)

    def test_high_bodies_reject_wrong_unit_or_incomplete_ring(self):
        v,tags=self.high_stance(False)
        with self.assertRaisesRegex(ValueError,"high-sided"):
            crew(v,tags,"chariot_archer")
        with self.assertRaisesRegex(ValueError,"boot sections"):
            crew(v[1:],tags[1:],"chariot")

    def test_reuse_uv_only_when_topology_is_unchanged(self):
        body=trimesh.creation.box()
        mapping=body.faces.flatten()
        coords=body.vertices[mapping]
        faces=np.arange(len(mapping)).reshape(-1,3)
        uv=np.arange(len(coords)*2).reshape(-1,2)/100.
        rgb=np.zeros((8,8,3),np.uint8)
        used,indices=np.arange(len(body.vertices)),np.arange(len(body.faces))
        with patch("refine_opening_uv.read_mesh",return_value=(coords,None,faces,uv,rgb)):
            trial=body.copy()
            trial.vertices=body.vertices+1.
            result=charts(body,trial,used,indices,1.,None,0)
            for x,y in zip(result,[mapping,faces,uv,rgb],strict=True):
                np.testing.assert_array_equal(x,y)
            with self.assertRaisesRegex(ValueError,"identical topology"):
                charts(body,trial,used[::-1],indices,1.,None,0)
            trial.faces=body.faces[::-1]
            with self.assertRaisesRegex(ValueError,"identical topology"):
                charts(body,trial,used,indices,1.,None,0)

    def test_padding_cannot_overwrite_neighbour(self):
        mask=np.zeros((20,20),bool)
        mask[6,4:6]=True
        use=mask.copy()
        mask[6,8]=True
        halo,index=margins(mask,use)
        self.assertTrue(halo[6,3])
        self.assertFalse(halo[6,6])
        self.assertFalse(halo[6,8])
        self.assertTrue(use[tuple(index[:,halo])].all())
        tex=np.zeros((30,30,3),np.uint8)
        allowed=np.zeros((30,30),bool)
        allowed[5:25,5:25]=use|halo
        grids=mask,use,np.array([False,True])
        changed=tex.copy()
        changed[11,9:11]=50
        self.assertEqual(audit_texture(changed,tex,allowed,grids,5)["changed"],2)
        changed[11,13]=30
        with self.assertRaisesRegex(ValueError,"outside"):
            audit_texture(changed,tex,allowed,grids,5)

    def test_unseen_chart_has_zero_observation_weight(self):
        use=np.ones((5,5),bool)
        rgb,w=pick_samples(use,np.full((8,8,3),200),np.zeros((8,8)))
        self.assertTrue(np.isfinite(rgb).all())
        self.assertFalse(w.any())


if __name__=="__main__":
    unittest.main()