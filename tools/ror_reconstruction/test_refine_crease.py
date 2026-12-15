"""Regression tests for the dense pass with a preserved UV layout."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import trimesh

from refine_crease import write_rest
from refine_suite import worker_command,require_plain_surface
from rig_gltf import TO_GLTF,save_glb,read_glb,accessor


class CreaseTests(unittest.TestCase):
    def test_dense_crossing_affects_overall_motion_count(self):
        from refine_review import clean_motion
        self.assertTrue(clean_motion(dict(peak_pairs=0)))
        self.assertTrue(clean_motion(dict(peak_pairs=0,dense=dict(peak=0))))
        self.assertFalse(clean_motion(dict(peak_pairs=0,dense=dict(peak=4))))
        self.assertFalse(clean_motion(dict(peak_pairs=1,dense=None)))

    def test_thin_comparison_rejects_a_changed_camera_or_sheet(self):
        from refine_detail import reference
        report=dict(name="trireme",registration=dict(period=30),baseline="original",
                    angle=30,previous_hash="a",hashes={"walk.glb":"c"})
        prior=dict(report,hashes={"walk.glb":"b"})
        self.assertEqual(reference(report,None),(Path("original")/"walk.glb","a"))
        self.assertEqual(reference(report,"parent",prior)[1],"b")
        for different in (dict(angle=32),dict(registration=dict(period=31)),
                          dict(previous_hash="d"),dict(name="unknown")):
            with self.assertRaises(ValueError):reference(report,"parent",dict(prior,**different))

    def test_patch_moves_each_uv_duplicate_and_leaves_uv_intact(self):
        original=trimesh.creation.box(extents=[10.,12.,16.])
        mesh=original.copy()
        mesh.vertices[0]+=[-.15,-.08,.12]
        ids=np.array([0,5,4,0,3,7,6,2,1,7,0])
        verts=original.vertices[ids]@TO_GLTF.T*.01
        uv=np.arange(2*len(ids),dtype=np.float32).reshape(-1,2)/32.
        binary=bytearray()
        at={}
        tree=dict(asset=dict(version="2.0"),bufferViews=[],accessors=[],
                  meshes=[dict(primitives=[dict(attributes=at)])])
        for key,data in [("POSITION",verts),("NORMAL",original.vertex_normals[ids]),("TEXCOORD_0",uv)]:
            idx=len(at)
            at[key]=idx
            info=dict(bufferView=idx,componentType=5126,count=len(ids),
                      type="VEC"+str(data.shape[1]),min=data.min(0).tolist(),max=data.max(0).tolist())
            tree["accessors"].append(info)
            raw=data.astype("<f4").tobytes()
            tree["bufferViews"].append(dict(buffer=0,byteOffset=len(binary),byteLength=len(raw)))
            binary.extend(raw)
        with TemporaryDirectory() as tmp:
            src=Path(tmp)/"source.glb"
            out=Path(tmp)/"edited.glb"
            save_glb(tree,binary,src)
            write_rest(src,out,.01,original,mesh)
            result,data=read_glb(out)
            p=accessor(result,data,at["POSITION"])
            normal=accessor(result,data,at["NORMAL"])
            np.testing.assert_allclose(p,mesh.vertices[ids]@TO_GLTF.T*.01,atol=1.e-7)
            np.testing.assert_allclose(result["accessors"][0]["min"],p.min(0))
            np.testing.assert_allclose(result["accessors"][0]["max"],p.max(0))
            np.testing.assert_allclose(normal,mesh.vertex_normals[ids]@TO_GLTF.T,atol=1.e-7)
            np.testing.assert_array_equal(accessor(result,data,at["TEXCOORD_0"]),uv)
            with self.assertRaises(ValueError):write_rest(src,out,.02,original,mesh)
            changed=mesh.copy()
            changed.faces=changed.faces[::-1]
            with self.assertRaises(ValueError):write_rest(src,out,.01,original,changed)

    def test_queue_preserves_special_component_constraints(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            (path/"basket.json").touch()
            require_plain_surface(path)
            for marker in ["oars.json","axle.json","feature.json","wheels.json"]:
                folder=path/marker.split(".")[0]
                folder.mkdir()
                (folder/marker).touch()
                with self.assertRaises(ValueError):require_plain_surface(folder)
            args=worker_command(path,"new","villager_farmer_carry",126,"example",dense=True,crease=True)
            self.assertEqual(args[-2:],["--queue","example/villager_farmer_carry"])
            self.assertIn("126",args)
            self.assertTrue(args[2].endswith("refine_crease.py"))
            with self.assertRaises(ValueError):worker_command(path,"v","x",126,"example",crease=True)
            with self.assertRaises(ValueError):worker_command(path,"v","x",0,"example",dense=True,crease=True)


if __name__=="__main__":
    unittest.main()