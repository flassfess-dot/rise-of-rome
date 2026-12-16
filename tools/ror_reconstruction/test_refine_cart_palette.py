"""Unit tests for local colour-only changes to an already split GLB."""
from copy import deepcopy
from io import BytesIO
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from refine_cart_palette import predict,spread,deck_weights,type_ids,preserve_shading
from refine_cart_publish import colour_view,install,pixels,signature
from rig_gltf import read_glb,save_glb


def scene(image):
    stream=BytesIO()
    Image.fromarray(image).save(stream,format="PNG")
    content=stream.getvalue()
    patch=content+bytes((-len(content))%4)
    data=b"abcd"+patch+b"efgh"
    tree=dict(images=[dict(bufferView=1,mimeType="image/png"),dict(bufferView=2,mimeType="image/png")],
              textures=[dict(source=1),dict(source=0)],
              materials=[dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=1)))],
              meshes=[dict(primitives=[dict(material=0)]) for _ in range(3)],
              bufferViews=[dict(buffer=0,byteLength=4),dict(buffer=0,byteOffset=4,byteLength=len(content)),
                           dict(buffer=0,byteOffset=4+len(patch),byteLength=4)],
              accessors=[dict(bufferView=0)])
    return tree,data


class CartPaletteTests(unittest.TestCase):
    def test_patch_preserves_other_views_even_if_png_size_changes(self):
        old=np.zeros((24,24,3),np.uint8)
        updated=old.copy()
        updated[2:22,2:22]=np.random.default_rng(42).integers(0,255,(20,20,3),dtype=np.uint8)
        allowed=np.zeros((24,24),bool)
        allowed[2:22,2:22]=True
        with tempfile.TemporaryDirectory() as name:
            a,b=Path(name)/"a.glb",Path(name)/"b.glb"
            save_glb(*scene(old),a)
            with self.assertRaisesRegex(ValueError,"atlas mutation"):
                install(a,b,old,updated,np.zeros_like(allowed))
            self.assertFalse(b.exists())
            self.assertEqual(install(a,b,old,updated,allowed),2)
            self.assertGreater(b.stat().st_size,a.stat().st_size)
            self.assertEqual(signature(*read_glb(a)),signature(*read_glb(b)))
            np.testing.assert_array_equal(pixels(*read_glb(b)),updated)
            with self.assertRaises(FileExistsError):
                install(a,b,old,updated,allowed)

    def test_preservation_check_detects_material_or_motion_changes(self):
        tree,data=scene(np.zeros((2,2,3),np.uint8))
        tree["buffers"]=[dict(byteLength=len(data))]
        baseline=signature(tree,data)
        altered=deepcopy(tree)
        altered["materials"][0]["doubleSided"]=True
        self.assertNotEqual(baseline,signature(altered,data))
        self.assertNotEqual(baseline,signature(tree,b"zzzz"+data[4:]))
        self.assertNotEqual(baseline,signature(tree,data[:-4]+b"jjjj"))

    def test_reject_conflicting_bindings(self):
        tree,_=scene(np.zeros((2,2,3),np.uint8))
        self.assertEqual(colour_view(tree),1)
        tree["accessors"].append(dict(bufferView=1))
        with self.assertRaisesRegex(ValueError,"shares"):
            colour_view(tree)
        tree["accessors"].pop()
        tree["materials"].append(dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0))))
        tree["meshes"][1]["primitives"][0]["material"]=1
        with self.assertRaisesRegex(ValueError,"shared"):
            colour_view(tree)

    def test_bilinear_endpoints_and_half_pixel(self):
        tile=np.arange(12).reshape(2,2,3)
        rays=np.array([[0,0],[.5,.5],[1.,1.]])
        np.testing.assert_allclose(predict(tile,rays),[tile[0,0],tile.mean((0,1)),tile[1,1]])

    def test_correction_cannot_diffuse_from_paint_to_timber(self):
        codes=np.array([[0,1,1],[0,2,2],[0,2,2]])
        delta=np.zeros((3,3,3),np.float32)
        delta[codes==2]=[40.,44.,180.]
        result=spread(codes,delta,.85)
        np.testing.assert_allclose(result,delta,atol=.0001)
        np.testing.assert_array_equal(type_ids(result[:,2]),[False,True,True])

    def test_shading_preserves_unused_islands(self):
        old=np.full((4,4,3),[57,35,22],dtype=np.uint8)
        seen=old.copy()
        seen[1:,1:]=[131,93,50]
        labels=np.zeros((4,4),int)
        labels[1:,1:]=2
        q=np.array([[.4,.4,131.,93.,50.,1.,0.]])
        result=preserve_shading(old,seen,labels,q)
        np.testing.assert_array_equal(result[labels==0],old[labels==0])
        self.assertTrue(np.all(result[labels!=0,0]>old[labels!=0,0]))
        self.assertTrue(np.all(result[labels!=0,0]>result[labels!=0,2]))

    def test_second_pass_keeps_deck_and_neighbours_and_limits_bright_rails(self):
        from refine_cart_palette import blend_finish
        codes=np.arange(7)[None,:]
        base=np.full((1,7,3),64,np.uint8)
        brighter=np.full_like(base,255)
        out=blend_finish(base,brighter,codes)
        np.testing.assert_array_equal(out[0,:2],base[0,:2])
        np.testing.assert_array_equal(out[0,2],103)
        np.testing.assert_array_equal(out[0,3],121)
        np.testing.assert_array_equal(out[0,4:],103)
        np.testing.assert_array_equal(base,64)
        self.assertEqual(out.dtype,np.uint8)

    def test_second_pass_keeps_chroma_within_material_bounds(self):
        from refine_cart_palette import blend_finish
        old=np.full((1,3,3),80,np.uint8)
        new=np.full_like(old,[50,50,140])
        codes=np.array([[2,3,4]])
        result=blend_finish(old,new,codes)
        np.testing.assert_array_equal(result[0,0],[60,60,100])
        np.testing.assert_array_equal(result[0,1],[68,68,92])
        np.testing.assert_array_equal(result[0,2],[68,68,92])
        for bad in (codes[:,:1],codes+10,-codes):
            with self.assertRaises(ValueError):blend_finish(old,new,bad)

    def test_limited_weight_for_oblique_board_views(self):
        codes=np.array([[1,2],[0,0]])
        samples=np.array([[0.,0.,40.,55.,91.,1.,0.]]*12+
                         [[0.,0.,30.,44.,60.,.5,1.],[1.,0.,15.,12.,31.,1.,1.]])
        w=deck_weights(samples,codes)
        self.assertEqual(w[-2],3.2)
        self.assertEqual(w[-1],1.)
        np.testing.assert_array_equal(w[:-2],np.ones(12))


if __name__=="__main__":
    unittest.main()