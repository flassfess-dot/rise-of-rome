"""Regression checks for a local translation on one fully rigid shell."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from refine_rebind import direction_set,displacement,influence,isolated_leaf,neighbourhood,save_track
from refine_review import valid_binding
from rig_gltf import TO_GLTF,accessor,read_glb,save_glb


class RigidLeafTests(unittest.TestCase):
    def test_periodic_falloff_is_independent_of_start_key(self):
        for times in ([3.5,4.,7.1],[2.25],[0.,22.5,23.5]):
            mask=influence(24,times)
            self.assertTrue(((mask>=0)&(mask<=1)).all())
            np.testing.assert_allclose(np.roll(mask,8),influence(24,(np.asarray(times)+8)%24),atol=1.e-7)
        np.testing.assert_allclose(influence(24,[22.,1.])[[22,23,0,1]],1.)
        self.assertEqual(influence(24,[22.,1.])[11],0.)
        np.testing.assert_allclose(np.linalg.norm(direction_set(137),axis=1),1.)

    def test_interpolate_before_rotating_including_wrap(self):
        r=torch.eye(3).repeat(32,1,1)
        r[8]=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        xyz=displacement(torch.tensor([[0.,0.,0.],[2.,0.,0.]]),r)
        np.testing.assert_allclose(xyz[[0,8,16,24,31]],[[0,0,0],[0,1,0],[2,0,0],[1,0,0],[.125,0,0]])

    def test_ignore_far_faces_but_capture_between_key_approaches(self):
        xyz=torch.zeros((36,9,3))
        xyz[:,:3,0]=4.
        xyz[27,:3,0]=1.4
        xyz[:,3:6,2]=2.
        f=torch.arange(9,dtype=torch.int32).reshape(-1,3)
        idx=torch.tensor([6,7,8])
        near,faces,part=neighbourhood(xyz,f,idx)
        self.assertEqual(near.shape,(36,6,3))
        self.assertEqual(faces.shape,(2,3))
        np.testing.assert_allclose(near[:,part],xyz[:,idx])
        np.testing.assert_allclose(near[:,faces.long()],xyz[:,f[[0,2]].long()])

    def test_reject_shared_joint_weight_or_descendants(self):
        skin=SimpleNamespace(names=["root","Surface.001","Surface.002"],parents=[-1,0,0],
                             ids=np.array([[0,1],[1,0],[1,0]]),weights=np.array([[1.,0.]]*3))
        verts=np.array([1,2])
        self.assertEqual(isolated_leaf(skin,verts),1)
        with self.assertRaises(ValueError):isolated_leaf(skin,verts[1:])
        skin.weights[0]=[.8,.2]
        with self.assertRaises(ValueError):isolated_leaf(skin,verts)
        skin.weights[0]=[1.,0.]
        skin.parents[2]=1
        with self.assertRaises(ValueError):isolated_leaf(skin,verts)

    def test_local_export_keeps_other_tracks_and_loops(self):
        tree=dict(asset=dict(version="2.0"),bufferViews=[],accessors=[],
            skins=[dict(joints=[3,4],inverseBindMatrices=0)],animations=[dict(
                channels=[dict(sampler=i,target=dict(node=i+3,path="translation")) for i in range(2)],
                samplers=[dict(output=1+i) for i in range(2)])])
        binary=bytearray()
        rotation=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        inv=np.stack([np.eye(4)]*2)
        inv[0,:3,:3]=(TO_GLTF@rotation).T
        for data,kind in [(inv.transpose(0,2,1),"MAT4"),(np.full((4,3),3.),"VEC3"),(np.full((4,3),2.),"VEC3")]:
            raw=data.astype('<f4').tobytes()
            tree["accessors"].append(dict(bufferView=len(tree["bufferViews"]),count=len(data),type=kind,componentType=5126))
            tree["bufferViews"].append(dict(buffer=0,byteOffset=len(binary),byteLength=len(raw)))
            binary.extend(raw)
        delta=np.array([[1.,2.,3.],[0.,0.,0.],[-1.,2.,-.75]])
        skin=SimpleNamespace(parents=[-1,0])
        with TemporaryDirectory() as tmp:
            src,dest=Path(tmp)/"source.glb",Path(tmp)/"dest.glb"
            save_glb(tree,binary,src)
            save_track(src,dest,.02,skin,dict(joint=1,local_delta=delta))
            saved,data=read_glb(dest)
            np.testing.assert_array_equal(accessor(saved,data,1),3.)
            actual=accessor(saved,data,2)
            np.testing.assert_allclose(actual[:3],2.+delta@rotation*.02)
            np.testing.assert_array_equal(actual[-1],actual[0])
            self.assertEqual(read_glb(src)[1],binary)
            with self.assertRaises(ValueError):save_track(src,dest,.02,skin,dict(joint=1,local_delta=delta[:-1]))

    def test_binding_requires_pixel_and_geometry_evidence(self):
        record=dict(vertices=11,supported=6,background=13)
        sample=dict(samples=120,dense=dict(samples=480,substeps=16,peak=0),peak_pairs=0,
            topology=dict(rest_crossing_pairs=0),
            binding=dict(maximum_px=1.1,acceleration_px=.55,samples=480,prior_contacts=20,
                times=[17,18],local_delta=[[0,0,0]]*30,vertices=list(range(11)),
                before=record,after=dict(record),lost_pixels=0))
        self.assertTrue(valid_binding(sample))
        for keys,x in [(("dense","peak"),1),(("dense","substeps"),4),(("binding","lost_pixels"),1),
                       (("binding","after","background"),14),(("binding","after","supported"),5),
                       (("binding","acceleration_px"),.651),(("topology","rest_crossing_pairs"),1)]:
            row=copy.deepcopy(sample)
            obj=row
            for key in keys[:-1]:obj=obj[key]
            obj[keys[-1]]=x
            self.assertFalse(valid_binding(row))


if __name__=="__main__":
    unittest.main()