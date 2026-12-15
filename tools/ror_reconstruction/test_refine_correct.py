"""Regression coverage for light pre-skin corrections and independent replay checks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
import trimesh

from night_worker import sha
from refine_correct import control_metadata,schedule,poses
from refine_correct_glb import animated_input,append_array,write_shapes
from refine_guard_correct import triangle_ratios
from refine_review import valid_correction,regressions
from refine_suite import adaptive_flags,require_plain_surface,verified
from rig_gltf import TO_GLTF,save_glb,read_glb,accessor


class CorrectiveTests(unittest.TestCase):
    def test_legacy_unsplit_controls_keep_their_source_settings(self):
        meta=dict(options=dict(maximum=.75,knots=12),samples=720,knots=12,selected_step=50)
        self.assertEqual(control_metadata(dict(meta,guard=[])),dict(meta,split=None))
        exact=dict(meta,split=dict(inserted=200,maximum_px=.045))
        self.assertEqual(control_metadata(exact),exact)
        for key in meta:
            missing=meta.copy()
            del missing[key]
            with self.assertRaises(KeyError):control_metadata(missing)

    def test_controls_are_cyclic_at_every_sampling_rate(self):
        for period,knots in [(30,4),(45,16),(60,24)]:
            keys=schedule(period,knots)
            self.assertTrue((keys>=0).all())
            self.assertTrue(((keys>0).sum(1)<=4).all())
            np.testing.assert_allclose(keys.sum(1),1.)
            np.testing.assert_allclose(keys[0,[0,1,-1]],[4/6,1/6,1/6])
            dense=schedule(period,knots,16)
            np.testing.assert_array_equal(dense[::16],keys)
            np.testing.assert_allclose(dense[8::16],(keys+np.roll(keys,-1,0))*.5)
            np.testing.assert_allclose(dense[-1],keys[-1]/16+keys[0]*15/16)
        for args in [(32,3),(12,13),(10,4,0)]:
            with self.assertRaises(ValueError):schedule(*args)

    def test_offset_rotates_with_the_skin_and_is_not_translated_twice(self):
        field=torch.tensor([[[[0.,-1.,0.,3.],[1.,0.,0.,4.],[0.,0.,1.,0.]]]])
        base=torch.tensor([[[2.,4.,0.]]])
        delta=torch.tensor([[[.4,.2,.3]],[[.2,0.,.1]]])
        points=poses(field,base,torch.tensor([[.25,.75]]),delta)
        torch.testing.assert_close(points,torch.tensor([[[1.95,4.25,.15]]]))

    def test_triangle_metrics_detect_turnover_and_long_edges(self):
        old=torch.tensor([[[0.,0.,0.],[1.,0.,0.],[0.,2.,0.]]])
        new=old.clone()
        new[:,2,1]*=-2.
        a,b=triangle_ratios(old,new,torch.tensor([[0,1,2]]),torch.tensor([[0,1],[0,2]]))
        torch.testing.assert_close(a,torch.tensor([[-2.]]))
        torch.testing.assert_close(b,torch.tensor([[1.,2.]]))

    def test_pre_skin_glb_has_one_clip_and_updates_uv_seams(self):
        mesh=trimesh.creation.box(extents=[10.,12.,16.])
        split=np.array([0,5,4,0,3,7,6,2,1,7,0])
        base=mesh.vertices[split]*.01
        attrs={}
        clip=dict(channels=[],samplers=[dict(input=0)])
        tree=dict(asset=dict(version="2.0"),bufferViews=[],accessors=[],nodes=[dict(mesh=0,skin=0)],
                  meshes=[dict(primitives=[dict(attributes=attrs)])],animations=[clip])
        raw=bytearray()
        append_array(tree,raw,np.arange(10)/15,"SCALAR")
        attrs["POSITION"]=append_array(tree,raw,base@TO_GLTF.T,"VEC3")
        attrs["NORMAL"]=append_array(tree,raw,mesh.vertex_normals[split]@TO_GLTF.T,"VEC3")
        weights=schedule(9,4)
        offsets=np.random.default_rng(23).uniform(-.24,.24,(4,8,3))
        np.testing.assert_array_equal(animated_input(tree,raw,base,9),np.repeat(base[None],9,axis=0))
        with TemporaryDirectory() as tmp:
            src=Path(tmp)/"source.glb"
            out=Path(tmp)/"edited.glb"
            save_glb(tree,raw,src)
            write_shapes(src,out,.01,mesh,offsets,weights)
            saved,data=read_glb(out)
            self.assertEqual(len(saved["animations"]),1)
            part=saved["meshes"][0]["primitives"][0]
            self.assertEqual(len(part["targets"]),4)
            self.assertTrue(all(set(t)=={"POSITION","NORMAL"} for t in part["targets"]))
            np.testing.assert_array_equal(accessor(saved,data,attrs["POSITION"]),accessor(tree,raw,attrs["POSITION"]))
            actual=animated_input(saved,data,base,9)
            np.testing.assert_allclose(actual,base+np.einsum("tu,uvc->tvc",weights,offsets[:,split])*.01,atol=1.e-7)
            np.testing.assert_allclose(actual[:,0],actual[:,3])
            for bad in [offsets*10,offsets[:3]]:
                with self.assertRaises(ValueError):write_shapes(src,out,.01,mesh,bad,weights)
            with self.assertRaises(ValueError):write_shapes(out,out,.01,mesh,offsets,weights)
            with self.assertRaises(ValueError):write_shapes(src,out,.02,mesh,offsets,weights)
            with self.assertRaises(ValueError):write_shapes(src,out,.01,mesh,offsets,weights*.8)
            saved["animations"][0]["samplers"][-1]["interpolation"]="STEP"
            with self.assertRaises(ValueError):animated_input(saved,data,base,9)

    def test_a_correction_needs_both_replays_and_a_clean_surface(self):
        check=dict(frames=181,targets=16,position_error_px=.0003,weight_error=.00001)
        dense=dict(substeps=16,samples=720,peak=0,corrective=dict(check,frames=721))
        metrics=dict(mean=.98,worst=.94,bottom=.95,rgb_mae=17.)
        topology=dict(rest_crossing_pairs=0,boundary_edges=0,edges_over_two_faces=0,**{"rest_area_under_1e-12_m2":0})
        base=dict(samples=180,peak_pairs=0,topology=topology,loop=0.,after=metrics,reference="a",hits=0,total_pairs=0)
        final=dict(area_min=.45,edge_min=.71,edge_max=1.28,maximum_px=.75,acceleration_px=.40,
                   support_px=.20,contacts=0,unsafe=0)
        info=dict(samples=720,knots=16,guard=[final],replay_px=.0001,options=dict(knots=16,maximum=.75))
        clean=dict(base,corrective=info,replay=check,dense=dense)
        self.assertTrue(valid_correction(clean))
        self.assertEqual(regressions(base,clean),[])
        for bad in [dict(dense=None),dict(dense=dict(dense,substeps=8)),dict(replay=dict(check,frames=180)),
                    dict(dense=dict(dense,peak=1)),dict(replay=dict(check,targets=8)),
                    dict(corrective=dict(info,guard=[])),dict(replay=dict(check,weight_error=.002)),
                    dict(corrective=dict(info,replay_px=float("nan")))]:
            item=dict(clean,**bad)
            self.assertFalse(valid_correction(item))
            self.assertIn("контроль формы шага",regressions(base,item))
        for key,value in dict(contacts=1,unsafe=3,area_min=.4,edge_min=.6,edge_max=1.4,
                              support_px=.31,acceleration_px=.67,maximum_px=.8).items():
            changed=dict(info,guard=[dict(final,**{key:value})])
            self.assertFalse(valid_correction(dict(clean,corrective=changed)))

    def test_manifest_binds_corrective_reference_and_forbids_plain_resume(self):
        with TemporaryDirectory() as tmp:
            dest=Path(tmp)
            for name in ("worst.png","old-worst.png","walk.glb","compare.mp4","scores.json","correction.npz","corrective.json"):
                (dest/name).touch()
            (dest/"geometry.json").write_text('{"corrective":{}}',encoding="utf-8")
            (dest/"corrective.json").write_text("{}",encoding="utf-8")
            hashes={f.name:sha(f) for f in dest.iterdir()}
            doc=dict(hashes=hashes,checks=[0,0],samples=180,registration=dict(period=45))
            (dest/"report.json").write_text(json.dumps(doc),encoding="utf-8")
            self.assertTrue(verified(dest))
            with self.assertRaises(ValueError):require_plain_surface(dest)
            with self.assertRaises(ValueError):adaptive_flags(dest,"worker")
            metadata=dest/"corrective.json"
            remap=dest/"openings.npz"
            remap.write_bytes(b"corner correspondence")
            self.assertFalse(verified(dest))
            info=dict(openings=dict(output=hashes["walk.glb"],remap=sha(remap)))
            metadata.write_text(json.dumps(info),encoding="utf-8")
            hashes[metadata.name]=sha(metadata)
            (dest/"report.json").write_text(json.dumps(doc),encoding="utf-8")
            self.assertTrue(verified(dest))
            remap.write_bytes(b"other")
            self.assertFalse(verified(dest))
            remap.write_bytes(b"corner correspondence")
            self.assertTrue(verified(dest))
            (dest/"correction.npz").write_bytes(b"changed")
            self.assertFalse(verified(dest))


if __name__=="__main__":
    unittest.main()
