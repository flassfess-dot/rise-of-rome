"""Small independent checks for the sprite-to-rig refinement stage."""
import unittest
from types import SimpleNamespace
from pathlib import Path
from refine_suite import worker_command
import numpy as np
from PIL import Image
import torch
import trimesh

from refine_source import split_blocks, PixelCentre
from refine_shape import reduce_closed, ROOT
from refine_legs import leg_transforms, skin_points
from refine_wheels import periodic
from refine_horse import transforms,team_tracks
from refine_contours import Kernels, gpu, edge_faces
from refine_contact import Contact, detect
from refine_detail import thin_region
from refine_color import refine, sample_indices
from refine_tune import quaternion_step


class RegistrationTests(unittest.TestCase):
    def test_duplicate_inside_direction(self):
        delta=[0,3,4,0,4,19,3,4,5,21,4,3,3]
        result,bounds=split_blocks(delta,4,3)
        self.assertEqual(bounds,[0,5,9,13])
        self.assertEqual(result[0].tolist(),[0,1,2,4])
        self.assertEqual(len(np.unique(result)),12)

    def test_earlier_member_can_be_extra(self):
        delta=[0,2,5,1,3,30,4,4,3]
        skip=[0,0,4,2,7,30,30,4,4]
        result,_=split_blocks(delta,4,2,skip)
        self.assertEqual(result[0].tolist(),[0,1,3,4])

    def test_reject_incomplete_sheet(self):
        with self.assertRaises(ValueError):
            split_blocks([0]*31,1)

    def test_specific_family_dispatch(self):
        for name,script in [("bowman","thin"),("chariot","wheels"),("cavalry","tune"),("shortsword","tune")]:
            cmd=worker_command(Path("scripts"),"example",name,243)
            self.assertEqual(Path(cmd[2]).name,"refine_"+script+".py")
            self.assertEqual(cmd[cmd.index("--steps")+1],"243")
            self.assertEqual("--horse" in cmd,name in {"chariot","cavalry"})

    def test_subsampling_above_float_precision(self):
        for n in [16777220,33554432,33554436]:
            ids=sample_indices(n,100,"cpu")
            self.assertLess(int(ids.max()),n)
            self.assertEqual(len(torch.unique(ids)),100)

    def test_thin_mask_is_independent_of_predictions(self):
        image=np.zeros((32,32),bool)
        image[4:24,4:15]=True
        image[12:14,14:28]=True
        area=thin_region(image)
        self.assertFalse(area[:,:17].any())
        self.assertTrue(area[12:14,20:28].all())
        self.assertFalse((area&~image).any())

    def test_grid_convention_does_not_move_pixels(self):
        sample=PixelCentre.__new__(PixelCentre)
        sample.orbit=SimpleNamespace(anchor=(6.5,7.5),canvas_size=16,frames_per_direction=1)
        sample.period=1
        sample.shift=0
        sample.images=[(Image.new("RGBA",(1,1),(255,2,3,255)),2,3)]
        self.assertEqual(sample.frame(0,0).getbbox(),(5,5,6,6))


class GeometryTests(unittest.TestCase):
    def test_holes_survive_reduction(self):
        ROOT.mkdir(exist_ok=True,parents=True)
        surface=trimesh.creation.torus(major_radius=3.,minor_radius=.4)
        result=reduce_closed(surface,570)
        self.assertTrue(result.is_volume)
        self.assertEqual(result.euler_number,0)
        self.assertEqual(result.body_count,1)
        self.assertLessEqual(len(result.faces),570)
        self.assertEqual(len(edge_faces(result.faces))*2,len(result.faces)*3)

    def test_kinematics_and_bind_pose(self):
        for count,segments,solver in [(2,3,leg_transforms),(4,4,transforms),(8,4,transforms)]:
            chain=np.zeros((3,count,segments+1,3))
            chain[:,:,:,2]=np.arange(segments+1)
            chain[1]=chain[1]@np.array([[1,0,0],[0,0,-1],[0,1,0]])
            chain[:,:,0:,1]+=np.arange(count)[None,:,None]*5
            joints,tips,world,pos=solver(chain,0)
            parent=np.einsum("tkij,kj->tki",world,tips-joints)+pos
            np.testing.assert_allclose(parent.reshape(3,count,segments,3),chain[:,:,1:])
            ids=np.arange(len(joints))[:,None]
            xyz=skin_points(tips,ids,np.ones(ids.shape),joints,world,pos)
            np.testing.assert_allclose(xyz[0],tips)
            np.testing.assert_allclose(xyz,parent)

    def test_dual_team_does_not_share_leg_centres(self):
        tracks=np.zeros((3,4,5,3))
        tracks[:,:,:,2]=np.arange(5)
        tracks[:,:,:,0]=np.array([16.,16.,-16.,-16.])[None,:,None]
        tracks[:,:,:,1]=np.array([-140.,-35.,-140.,-35.])[None,:,None]
        team=team_tracks(tracks)
        self.assertEqual(team.shape,(3,8,5,3))
        self.assertTrue((team[:,:4,:,0]<0).all())
        self.assertTrue((team[:,4:,:,0]>0).all())
        self.assertEqual(len(np.unique(team[0,:,-1],axis=0)),8)
        np.testing.assert_array_equal(np.diff(team,axis=2)[:,:4],np.diff(tracks,axis=2))

    def test_wheel_phase_has_direction(self):
        for spokes in [6,8]:
            theta=np.linspace(0,np.pi,360,endpoint=False)
            angle=np.arange(45)*(2*np.pi/45)
            data=np.array([.5+.4*np.cos(spokes*(theta[None]+s*angle[:,None])) for s in [1,-1]])
            metrics=periodic(data)
            self.assertEqual(spokes,metrics["spokes"])
            self.assertAlmostEqual(metrics["turns"],1)
            self.assertAlmostEqual(metrics["step"],8)

    def test_rotations_are_proper(self):
        q=torch.tensor([[.03,.01,-.1],[.5,.4,.3],[0.,0.,0.]])
        rot=quaternion_step(q)
        torch.testing.assert_close(rot@rot.mT,torch.eye(3).expand(3,3,3))
        torch.testing.assert_close(torch.linalg.det(rot),torch.ones(3))


@unittest.skipUnless(torch.cuda.is_available(),"CUDA required")
class CudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.k=Kernels()

    def test_shared_atlas(self):
        src=np.zeros((16,16,3),np.uint8)
        rays=gpu(np.tile([.5,.5,20,40,60],(200,1)))
        out=refine(src,rays,passes=15)
        self.assertLess(abs(out[7,7].astype(float)-[20,40,60]).max(),3)
        self.assertEqual(out[0,0].sum(),0)

    def test_zbuffer_and_atlas_lookup(self):
        src=gpu([[0,0,1],[4,0,1],[0,4,1],[0,0,5],[4,0,5],[0,4,5]])
        camera=gpu([[1,0,0,0],[0,1,0,0],[0,0,1,0]])
        indices=gpu([[0,1,2],[3,4,5]],torch.int32)
        tex=gpu([[1,1],[1,1],[1,1],[0,0],[1,0],[0,1]])
        coords=torch.full((5,5,2),-1.,device="cuda")
        uv=torch.empty_like(src)
        z=torch.zeros((5,5),dtype=torch.int32,device="cuda")
        self.k.call("project",6,1,1,src,camera,uv,6)
        self.k.call("depth",2,1,1,uv,indices,z,6,2,5)
        self.k.call("atlas_coords",2,1,1,uv,indices,z,tex,coords,6,2,5)
        self.assertEqual(int((z!=0).sum()),15)
        np.testing.assert_allclose(coords[1,2].cpu().numpy(),[.5,.25])
        self.assertEqual(coords[4,4,0].item(),-1)

    def test_crossing_and_clear_subsets(self):
        pose=np.array([[0,0,0],[3,0,0],[0,3,0],[1,1,-1],[1,1,1],[1.5,1.1,1]])
        xyz=gpu(np.stack([pose,pose]))
        xyz[1,3:,2]+=5
        faces=gpu([[0,1,2],[3,4,5]],torch.int32)
        found=detect(self.k,xyz,faces)
        self.assertEqual(len(found),1)
        self.assertEqual(found[0,0].item(),0)
        contact=Contact(SimpleNamespace(k=self.k,faces=faces))
        contact.refresh(xyz)
        xyz.requires_grad_(True)
        score=contact.loss(xyz)
        score.backward()
        self.assertGreater(float(score.detach()),0)
        self.assertLess(float(contact.loss(xyz.detach()-.01*xyz.grad)),float(score.detach()))
        self.assertEqual(float(xyz.grad[1].abs().sum()),0)


if __name__=="__main__":
    unittest.main()