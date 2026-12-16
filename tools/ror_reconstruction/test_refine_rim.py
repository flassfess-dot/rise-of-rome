"""Regression cases for independent teams, common local wheel edits and the donor clock."""
import unittest
from types import SimpleNamespace
from io import BytesIO
from PIL import Image
import numpy as np
import torch

from refine_actor_glb import owner
from refine_actor_roles import actors,ownership
from refine_rider_movie import rider_phase
from refine_rim_finish import chart,polish
from refine_material import material_map
from refine_cart_publish import span
from refine_rim_fit import Pair,constrain_outer


class RollingTests(unittest.TestCase):
    def test_driver_and_pair(self):
        names=["Horse.L","Horse.R","Driver","Drawbar","Wheel.L","Frame"]
        expected=["horse","horse","driver","chariot","chariot","chariot"]
        unit="scythed_chariot"
        self.assertEqual(list(ownership(np.asarray(names),unit)),expected)
        self.assertEqual([owner(key,actors(unit)[2]) for key in names],expected)
        self.assertEqual(actors("chariot"),actors(unit))
        self.assertEqual(actors("chariot_archer")[2],"archer")
        with self.assertRaises(ValueError):actors("unknown")

    def test_phase_registration(self):
        times=np.arange(45)
        donor=np.array([rider_phase(t) for t in times])
        np.testing.assert_array_equal(donor[::3],np.arange(0,30,2))
        np.testing.assert_array_equal(np.unique(donor),np.arange(30))
        self.assertLessEqual(np.abs(donor*3-times*2).max(),1)
        self.assertEqual(rider_phase(45),0)

    def test_local_edit_rotates(self):
        r=torch.tensor([[[[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]]],
                        [[[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]]]])
        pair=SimpleNamespace(rot=r,orig=torch.tensor([[[3.,8.,9.]],[[3.,5.,12.]]]))
        out=Pair.pose(pair,torch.tensor([[0.,2.,0.]]))
        torch.testing.assert_close(out,torch.tensor([[[3.,10.,9.]],[[3.,5.,14.]]]))

    def test_tread_keeps_hub_and_extensions(self):
        v=torch.tensor([[0.,3.,1.],[32.,47.,0.],[0.,0.,47.45]])
        obj=SimpleNamespace(v=v,center=torch.zeros_like(v))
        limit=constrain_outer(obj,"chariot")
        d=torch.zeros_like(v)
        d[-1,2]=1.25
        answer=limit(d)
        torch.testing.assert_close(answer[:2],torch.zeros_like(v[:2]))
        self.assertLess(abs(float(answer[-1,2])-.035),1.e-4)

    def test_material_footprint(self):
        x=np.array([[0.,26.,0.],[0.,0.,46.],[29.,7.,6.]])
        textured=chart(x,True)
        np.testing.assert_allclose(textured[:,0],[.52,.92,.92])
        np.testing.assert_allclose(textured[:,1],.25)
        np.testing.assert_allclose(chart(x,False),np.tile([.5,.75],(3,1)))

    def test_polish_only_updates_metal_response(self):
        def packed(layer):
            buf=BytesIO()
            Image.fromarray(layer).save(buf,format="PNG")
            blob=buf.getvalue()
            slot=dict(index=0,texCoord=1)
            tree=dict(materials=[dict(pbrMetallicRoughness=dict(metallicRoughnessTexture=slot))],
                      textures=[dict(source=0)],images=[dict(bufferView=1)],bufferViews=[
                      dict(byteOffset=0,byteLength=4),dict(byteOffset=4,byteLength=len(blob)),
                      dict(byteOffset=4+len(blob),byteLength=3)])
            return tree,b"test"+blob+b"end"
        layer=material_map(estimated=True,rim_finish=True)
        tree,data=packed(layer)
        updated=polish(tree,data)
        chunks=[bytes(updated[slice(*span(tree,i))]) for i in range(3)]
        self.assertEqual(chunks[0],b"test")
        self.assertEqual(chunks[2],b"end")
        np.testing.assert_array_equal(np.asarray(Image.open(BytesIO(chunks[1]))),material_map())
        layer[-1,-1,1]=0
        with self.assertRaises(ValueError):polish(*packed(layer))