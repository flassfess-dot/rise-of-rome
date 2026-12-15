"""Checks on fitting, reloading and rejecting incorrect stroke motion."""
import unittest
import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation

from refine_fit import Skin
from refine_hull_cut import cap,trim
from refine_oars import anchors,assemble,geometry,sail_weights,spine,template
from refine_oar_seats import bounds,interpolate,strike
from refine_review import regressions
from refine_rowing_audit import audit_rows


class RowTests(unittest.TestCase):
    def test_sloping_cut_retains_closed_oriented_surface(self):
        box=trimesh.creation.icosphere(subdivisions=2,radius=100.)
        n=len(box.vertices)
        skin=Skin(["Hull"],[-1],np.zeros((1,3)),np.ones((1,3)),np.zeros((n,4),int),
                  np.tile([1.,0.,0.,0.],(n,1)),np.eye(3)[None,None],np.zeros((1,1,3)))
        out,rig,nf=trim(box,skin,62.7,.19)
        self.assertTrue(out.is_volume and out.is_winding_consistent)
        self.assertEqual(out.euler_number,2)
        self.assertLess(nf,len(out.faces))
        np.testing.assert_allclose(rig.points(out.vertices)[0],out.vertices,atol=1.e-8)
        x,y,z=out.vertices.T
        self.assertTrue((abs(x)<=62.7+.19*z+1.e-7).all())

    def test_concave_cap_and_hole_guard(self):
        xyz=np.array([[1.,0.,0.],[1,3,0],[1,3,2],[1,1,1],[1,0,2]])
        faces=cap(xyz,np.arange(5))
        self.assertEqual(len(faces),3)
        p,q,r=xyz[faces].transpose(1,0,2)
        area=np.cross(q-p,r-p)[:,0]/2
        self.assertTrue(np.all(area>0))
        self.assertAlmostEqual(area.sum(),4.5)
        with self.assertRaises(ValueError):cap(xyz,np.arange(4,-1,-1))

    def test_two_banks_from_one_cloud(self):
        cloud=[]
        for i,y in enumerate(anchors()):
            for x in range(78,141 if i<8 else 106):
                z=(12.-.44*(x-109)) if i<8 else (4.-.31*(x-90))
                cloud.extend([(x,y+a,z+b) for a,b in [(0,0),(.5,.4),(-.5,-.4)]])
        fits=spine(np.array(cloud),0,1)
        np.testing.assert_allclose(fits[:,0],anchors(),atol=.1)
        np.testing.assert_array_equal(fits[:,4],np.repeat([140,105],[8,7]))
        with self.assertRaises(ValueError):spine(np.empty((0,3)),0,1)

    def test_fixed_surface_and_straight_oars(self):
        body=trimesh.creation.box(extents=[12.,58.,80.])
        body.apply_translation([0,0,95])
        t=5
        r=Rotation.from_rotvec(np.arange(t)[:,None]*[.02,.03,-.01]).as_matrix()
        h=np.dstack((r,np.arange(t)[:,None]*[.7,.3,.2]))
        data=np.zeros((t,2,15,5))
        data[:,:,:,0]=anchors()
        data[:,:,:,1]=12.
        data[:,:,:,2]=np.arange(t)[:,None,None]*.08
        data[:,:,:,3]=-.2
        data[:,:,:,4]=np.arange(t)[:,None,None]*4.+121.
        a,b,length,dry=geometry(data,h,65.,.72)
        dry[:,:,1]*=.6
        ports=np.broadcast_to(np.linspace(.1,2.,t)[:,None],length.shape)
        shape=template()[0]
        pivots,joint,w=sail_weights(body.vertices)
        wind=np.broadcast_to(np.arange(t)[:,None,None]*[0,.12,.34],(t,len(pivots),3))
        field=(np.zeros_like(body.vertices),wind)
        ship,rig=assemble(body,h,3,(a,b,length,dry),shape,field,ports)
        self.assertTrue(ship.is_volume)
        self.assertEqual(len(rig.names),251)
        self.assertEqual(ship.body_count,31)
        self.assertTrue((rig.weights>=0.).all())
        np.testing.assert_allclose(rig.weights.sum(1),1.)
        frame=rig.points(ship.vertices)
        np.testing.assert_allclose(frame[3],ship.vertices,atol=1.e-7)
        for k in range(t):
            offset=np.vstack([np.zeros((1,3)),wind[k]])
            ref=(body.vertices+(offset[joint]*w[:,:,None]).sum(1))@r[k].T+h[k,:,3]
            np.testing.assert_allclose(frame[k,:len(body.vertices)],ref,atol=1.e-7)
            oars=frame[k,len(body.vertices):].reshape(30,14,10,3)
            line,step,plane=audit_rows(oars)
            self.assertLess(max(line,plane),1.e-7)
            self.assertGreater(step,0.)
            local=(oars.reshape(30,140,3)-a[k,:,None])@b[k]
            np.testing.assert_allclose(local[:,0,0],-ports[k],atol=1.e-7)
            np.testing.assert_allclose(local[:,-1,0],length[k])
            np.testing.assert_allclose(local[:,:,1:],shape[:,1:3]+dry[k,:,None]*shape[:,3:],atol=1.e-7)

    def test_closing_interval_controls_both_neighbours(self):
        allowed=np.full((3,4,2),8.)
        allowed[2,2,0]=4.
        extension,gaps=bounds(allowed,.22)
        np.testing.assert_allclose(extension[:,0],[3.78,7.78,3.78])
        self.assertGreaterEqual(gaps.min(),.21999)
        a=np.array([[[0.,0,0]],[[1,2,3]]])
        b=Rotation.from_euler("z",[170.,-170.],degrees=True).as_matrix()[:,None]
        p,q=interpolate(a,b,2)
        np.testing.assert_allclose(p[3,0],a[1,0]*.5)
        np.testing.assert_allclose(q[3,0],np.diag([-1,-1,1]),atol=1.e-9)

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA required")
    def test_rays_choose_outer_hull_not_far_surface(self):
        tris=np.array([[[x,-2.,-2.],[x,2.,-2.],[x,0.,2.]] for x in (-7.,1.,-2.)])
        starts=np.array([[[4.,0.,0.],[4.,.1,.1]],[[6.,-.1,0.],[6.,.15,0.]]])
        hit=strike(tris,starts,np.tile([-1.,0.,0.],(2,1)))
        np.testing.assert_allclose(hit,[3.,5.])

    def test_review_requires_reloaded_oars_without_gaps_or_crossings(self):
        source=dict(reference="x",samples=120,peak_pairs=8,hits=20,total_pairs=54,loop=0.,
                    topology=dict(rest_crossing_pairs=0,boundary_edges=0,edges_over_two_faces=0,
                                  **{"rest_area_under_1e-12_m2":0}),
                    after=dict(mean=.98,worst=.94,bottom=.95,rgb_mae=17.))
        info=dict(samples=480,oars=30,measurements=14400,line_error_px=.0003,
                  plane_error_px=.0004,step_min_px=.2,gap_max_px=.8)
        candidate=dict(source,oars=True,peak_pairs=0,hits=0,total_pairs=0,
                       dense=dict(substeps=16,peak=0,rowing=info))
        self.assertEqual(regressions(source,candidate),[])
        for change in (dict(oars=29),dict(gap_max_px=1.1),dict(line_error_px=.05),dict(measurements=0)):
            variant=dict(candidate,dense=dict(candidate["dense"],rowing=dict(info,**change)))
            self.assertIn("вёсла",regressions(source,variant))
        self.assertIn("вёсла",regressions(source,dict(candidate,dense=None)))
        self.assertIn("вёсла",regressions(candidate,source))


if __name__=="__main__":
    unittest.main()