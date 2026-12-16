"""The loading edge can move without moving the deck planes or the crew."""
import unittest

import numpy as np

from refine_overhang import FIT,START,reshape,clearance
from refine_woodwork import CARTS,chassis


def sample(name):
    parts=chassis(name)
    z=CARTS[name].z
    feet=np.column_stack([np.linspace(-8.,8.,40),np.linspace(54.,94.,40),np.full(40,z+.18)])
    tags=[np.full(len(mesh.vertices),kind) for kind,mesh in parts]
    return np.vstack([*(mesh.vertices for _,mesh in parts),feet]),np.concatenate([*tags,np.full(40,"Driver")])


class OverhangTests(unittest.TestCase):
    def test_only_the_two_rear_members_and_short_deck(self):
        for name in FIT:
            v,tags=sample(name)
            old=v.copy()
            q=reshape(v,tags,name)
            np.testing.assert_array_equal(v,old)
            moved=(v!=q).any(1)
            self.assertEqual(int((moved&(tags=="Frame")).sum()),8)
            self.assertEqual(int((moved&(tags=="Deck")).sum()),64 if name=="chariot" else 0)
            self.assertFalse(moved[~np.isin(tags,["Deck","Frame"])|(v[:,1]<=START)].any())
            self.assertTrue(np.all(q[moved,1]<old[moved,1]))
            np.testing.assert_array_equal(q[tags=="Deck",2],old[tags=="Deck",2])
            self.assertGreater(min(clearance(q,tags,tags=="Driver",name).values()),1.)

    def test_reject_unsupported_heel_and_timber(self):
        for name in FIT:
            v,tags=sample(name)
            q=reshape(v,tags,name)
            q[-1,1]=q[tags=="Deck",1].max()
            with self.assertRaises(ValueError):clearance(q,tags,tags=="Driver",name)
            q[-1]=v[-1]
            q[(tags=="Frame")&(q[:,1]>START),0]+=100.
            with self.assertRaises(ValueError):clearance(q,tags,tags=="Driver",name)

    def test_reject_warped_or_wrong_platform(self):
        v,tags=sample("chariot")
        with self.assertRaises(ValueError):reshape(v,tags,"scythed_chariot")
        q=reshape(v,tags,"chariot")
        q[0,2]+=.2
        with self.assertRaises(ValueError):clearance(q,tags,tags=="Driver","chariot")


if __name__=="__main__":
    unittest.main()