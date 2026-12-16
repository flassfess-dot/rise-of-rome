"""Separated fittings must stay attached to the right bones and leave the cart rigid."""
import unittest

import numpy as np
import trimesh

from refine_fit import Skin
from refine_hitch import connect,link_stats
from refine_woodwork import tow


def fixture(name):
    pair=name=="scythed_chariot"
    q=[(0.,-18.,94.)] if pair else [(i*24.,-9.,101.6) for i in (-1,1)]
    parts=[trimesh.creation.box(extents=[.5]*3).apply_translation(loc) for loc in q]
    n=sum(len(p.vertices) for p in parts)
    mesh=trimesh.util.concatenate(parts+[m for _,m in tow(name)])
    roles=np.full(len(mesh.vertices),"Frame",dtype="<U12")
    roles[:n]="Drawbar" if pair else "Horse"
    ids=np.zeros((len(roles),4),dtype=np.int32)
    weights=np.zeros_like(ids,float)
    weights[:,0]=1.
    if not pair:ids[:n,0]=1
    bones=np.zeros((2,3))
    pos=np.zeros((3,2,3))
    pos[1,1,1]=.4
    rig=Skin(["Detail.Frame","Neck"],[-1,0],bones,bones,ids,weights,
             np.tile(np.eye(3),(3,2,1,1)),pos)
    return mesh,rig,rig.points(mesh.vertices),roles,name


class HitchTests(unittest.TestCase):
    def test_only_sockets_follow_the_harness_fully(self):
        inputs=fixture("chariot")
        v0=inputs[0].vertices.copy()
        mesh,skin,points,role,links=connect(*inputs)
        stats=link_stats(mesh,points,role,links)
        self.assertEqual(stats["target"],"Horse")
        self.assertEqual(len(links),2)
        self.assertTrue(np.array_equal(inputs[0].vertices,v0))
        self.assertTrue(np.array_equal(v0[role=="Horse"],mesh.vertices[role=="Horse"]))
        self.assertTrue(np.array_equal(inputs[1].ids[role=="Hitch",0],np.zeros(196)))
        for (span,anchor),cap in zip(links,stats["caps"],strict=True):
            self.assertEqual(len(cap),13)
            self.assertTrue(np.all(skin.ids[cap]==skin.ids[anchor]))
            self.assertTrue(np.allclose(points[1,cap]-points[0,cap],[0.,.4,0.]))
            self.assertTrue(np.allclose(points[1,span[-2]],points[0,span[-2]]))
        self.assertTrue(np.allclose(skin.points(mesh.vertices),points))

    def test_team_has_a_single_rigid_pole(self):
        mesh,skin,points,role,links=connect(*fixture("scythed_chariot"))
        stats=link_stats(mesh,points,role,links)
        self.assertEqual(stats["target"],"Drawbar")
        self.assertEqual(len(links),1)
        self.assertEqual(stats["vertices"],86)
        self.assertTrue(np.allclose(points,mesh.vertices))

    def test_refuse_a_shaft_crossing_a_part_boundary(self):
        items=fixture("chariot")
        items[3][-4]="Driver"
        with self.assertRaisesRegex(ValueError,"shaft boundary"):
            connect(*items)

    def test_reject_stretched_pole(self):
        mesh,_,points,role,links=connect(*fixture("scythed_chariot"))
        points[1,-1,0]+=50.
        with self.assertRaisesRegex(ValueError,"Overstretched"):
            link_stats(mesh,points,role,links)


if __name__=="__main__":
    unittest.main()