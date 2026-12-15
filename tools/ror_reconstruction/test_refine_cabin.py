"""Regression tests for the driver's independent mesh and local recovery of spline controls."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from refine_assembly import groups,coach_parts
from refine_cabin_review import clip_section
from refine_recover import protect
from refine_review import valid_standing


class StandingTests(unittest.TestCase):
    def test_only_destructive_controls_in_failed_keys(self):
        w=torch.tensor([[1.,0.],[.5,.5],[0.,1.]])
        tags=torch.tensor([[2,1,1],[0,2,1],[1,1,3]])
        lower=torch.tensor([True,False,True])
        self.assertTrue(torch.equal(protect(w,tags,lower),
                                    torch.tensor([[True,False,False],[False,False,True]])))
        with self.assertRaises(ValueError):protect(w,tags,lower[:2])

    def test_no_bridge_or_isolated_driver_vertex(self):
        v=np.tile(np.array([[0.,0.,57],[0.,2.,150],[0.,1.,210]]),(4,1))
        f=np.arange(12).reshape(4,3)
        edges=np.concatenate([f[:,[0,1]],f[:,[0,2]]])
        mesh=SimpleNamespace(vertices=v,faces=f.copy(),edges_unique=edges)
        labels=np.repeat(np.arange(4),3)
        rig=SimpleNamespace(names=["Base","Occupant","Wheel.R","Wheel.L"],
            ids=labels[:,None],weights=np.ones((len(labels),1)))
        np.testing.assert_array_equal(groups(mesh,rig,labels==1),labels)
        mesh.faces[0,0]=4
        with self.assertRaises(ValueError):groups(mesh,rig,labels==1)
        mesh.faces=f
        with self.assertRaises(ValueError):groups(mesh,rig,(labels==1)|(labels==0))

    def test_hiding_the_driver_never_removes_the_cart(self):
        names=np.array(["Deck","Wheel.R","Driver","Frame","Body","Wheel.L","Horse","Rail"])
        labels=np.array([0,2,1,0,0,3,0,0])
        groups,titles=coach_parts(labels,names)
        self.assertEqual(titles[groups[2]],"Driver")
        self.assertEqual(len(set(groups)),len(names))
        self.assertIn("Painted box",titles)
        self.assertIn("Wooden frame",titles)
        for missing in ("Driver","Frame","Body","Wheel.R","Deck","Horse"):
            with self.assertRaises(ValueError):coach_parts(labels,np.where(names==missing,"Trim",names))
        with self.assertRaises(ValueError):coach_parts(labels,np.roll(names,1))

    def test_decks_are_open_at_the_rear_and_have_distinct_woodwork(self):
        from refine_woodwork import CARTS,chassis,furnishings
        for key,c in CARTS.items():
            frame=chassis(key)
            items=frame+furnishings(key)
            self.assertTrue(all(m.is_volume and m.area_faces.min()>1.e-6 for _,m in items))
            floor,box=items[:2]
            self.assertEqual(floor[0],"Deck")
            self.assertAlmostEqual(floor[1].bounds[1,2],c.z)
            self.assertEqual(box[0],"Body")
            rear=box[1].vertices[:,1]>c.end-1.5
            self.assertTrue(rear.any())
            self.assertGreater(np.abs(box[1].vertices[rear,0]).min(),c.width-5.)
            self.assertGreater(len([k for k,m in items if k=="Frame"]),2)
            self.assertTrue(all(m.bounds[1,2]<c.z-3 for k,m in frame if k=="Frame"))

    def test_structural_members_do_not_interpenetrate(self):
        from refine_woodwork import CARTS,chassis,furnishings
        from refine_opening_field import solid
        for key in CARTS:
            parts=chassis(key)+furnishings(key)
            bodies=[solid(m.vertices,m.faces) for _,m in parts]
            for i,left in enumerate(bodies):
                for j,right in enumerate(bodies[:i]):
                    self.assertEqual((left^right).num_tri(),0,(key,parts[i][0],parts[j][0]))

    def test_low_rear_mounts_are_outside_the_painted_box(self):
        from refine_woodwork import CARTS,furnishings
        key="chariot_archer"
        exterior=[m for label,m in furnishings(key) if label=="Upright"]
        self.assertEqual(len(exterior),4)
        self.assertEqual(sum(m.centroid[0]<0 for m in exterior),2)
        for obj in exterior:
            self.assertGreater(np.abs(obj.vertices[:,0]).min(),CARTS[key].width)
            self.assertLess(np.abs(obj.vertices[:,0]).max(),CARTS[key].axle)

    def test_both_ends_remain_with_the_archer(self):
        import trimesh
        from refine_coach import assign
        driver=trimesh.creation.box(extents=[172,16,155]).apply_translation([-6,-35,133])
        wheels=[trimesh.creation.box().apply_translation([s*50,70,37]) for s in (-1,1)]
        mesh=trimesh.util.concatenate([driver]+wheels)
        rig=SimpleNamespace(names=["Driver","Wheel.R","Wheel.L"],
            ids=np.repeat(np.arange(3),8)[:,None],weights=np.ones((24,1)))
        tags=assign(mesh,rig,"chariot_archer")
        self.assertTrue((tags[:8]=="Driver").all())
        for s in (-1,1):
            clipped=mesh.copy()
            v=clipped.vertices[:8]
            v[v[:,0]*s>0,0]=s*40.
            with self.assertRaises(ValueError):assign(clipped,rig,"chariot_archer")

    def test_two_reordered_animals_stay_separate(self):
        import trimesh
        from refine_attachment import named_team
        cubes=[trimesh.creation.box().apply_translation([i,0.,0.]) for i in [3.,15.,-3.]]
        mesh=trimesh.util.concatenate(cubes)
        a,b=np.arange(16,24),np.arange(8)
        pieces=named_team(mesh,[8,8],[a,b])
        self.assertEqual([len(x.vertices) for x in pieces],[8,8,8])
        for bad in ([a,a],[b,a],[a,np.r_[b[:7],10]]):
            with self.assertRaises(ValueError):named_team(mesh,[8,8],bad)

    def test_section_is_a_view_only(self):
        v=np.array([[0.,0.,1.],[1,0,-1.],[0,1,-1.],[0,0,2.],[1,0,2.],[0,1,2.]])
        f=np.arange(6).reshape(2,3)
        keep=np.array([True,True])
        part=np.array([False,True])
        q,tri,uv=clip_section(v,v[:,:2],f,part,keep,v[:,2])
        self.assertEqual(len(tri),3)
        self.assertTrue(np.all(q[tri[1:],2]<=0.))
        np.testing.assert_array_equal(tri[0],f[1])
        np.testing.assert_allclose(q[:,:2],uv)
        self.assertEqual(v[0,2],1.)

    def test_reject_stale_component_counts_or_contact(self):
        a,b="a"*64,"b"*64
        proof=dict(source=a,output=b,kind="axle",locked=7)
        top=dict(component_vertices=[100,20,12,12],faces=270,vertices_after_weld=144)
        s=dict(source=a,output=b,fixed=7,remap="c"*64,driver=20,components=4,driver_faces=36,
               vertices=144,faces=270,original_faces=200,preserved=190,station=5,sole=4,floor=6,
               samples=5760,contacts=0,views=32,period=45,gap_px=.18)
        def allowed(**kw):
            meta=dict(standing=dict(s,**kw),attachment=proof,parent=dict(hash=a))
            return valid_standing(dict(corrective=meta,name="chariot_archer",samples=180,
                                        glb=b,topology=top,bones=18))
        self.assertTrue(allowed())
        for test in (dict(driver=19),dict(contacts=1),dict(remap="other"),dict(sole=0),
                     dict(components=3),dict(gap_px=-.01),dict(station=28),dict(source=b)):
            self.assertFalse(allowed(**test))