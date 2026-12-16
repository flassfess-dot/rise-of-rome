import unittest

import numpy as np
import trimesh

from refine_tail_glb import chart,vacant
from refine_tail_ring import Ring,collar,loop,stitch
from refine_tail_fit import dark,start,swatch


class Tail(unittest.TestCase):
    def test_patch_closes_cut(self):
        # Keep a box up to its waist. Verify incidence and winding across a
        # zipper with unequal edge counts, including the cylindrical UV seam.
        mesh=trimesh.creation.box()
        drop=mesh.vertices[:,2]>0
        cut=loop(mesh.faces,drop)
        u=np.full((len(cut),1),.5)
        ring=Ring(np.flatnonzero(~drop),cut,u,np.arange(len(cut))/len(cut),~drop)
        part,whole,recipe=collar(mesh.faces,ring)
        self.assertEqual(len(part),len(whole)+len(recipe))
        self.assertTrue(np.allclose(ring.section(mesh.vertices)[:,2],0))
        patch=stitch(ring.fraction,13,5)
        f=np.vstack([part,patch+len(ring.old)])
        combined=trimesh.Trimesh(np.zeros((f.max()+1,3)),f,process=False)
        self.assertTrue(combined.is_watertight and combined.is_winding_consistent)
        self.assertEqual(combined.euler_number,2)
        uv=chart(ring,13,5,patch)
        self.assertTrue((np.ptp(uv[:,:,0],axis=1)<.25).all())
        a,b,c=uv.transpose(1,0,2)
        det=(b-a)[:,0]*(c-a)[:,1]-(b-a)[:,1]*(c-a)[:,0]
        self.assertTrue(np.all(det>0))

    def test_no_second_cut(self):
        f=trimesh.creation.box().faces
        with self.assertRaises(ValueError):loop(np.vstack([f,f+8]),np.tile(np.arange(8)%2==0,2))

    def test_vacancy(self):
        uv=np.array([[0.,0.],[.6,0.],[.6,.6]])
        f=np.array([[0,1,2]])
        x,y=vacant(uv,f,96,12,16,5)
        self.assertTrue(min(x,y)>=5 and max(x,y)>=63)
        with self.assertRaises(ValueError):vacant(uv,f,96,90,90,5)

    def test_sources(self):
        rgba=np.array([[24,16,12,255],[24,16,12,0],[54,41,98,255],[167,142,102,255]])
        self.assertEqual(dark(rgba).tolist(),[True,False,False,False])
        cam=np.zeros((32,3,4))
        cam[:,:2,3]=1
        data=np.broadcast_to(rgba[0],(3,32,3,3,4)).copy()
        report=swatch(data,cam)
        self.assertEqual(report["colours"][1],[24.,16.,12.])
        data[:,:3]=rgba[1]
        with self.assertRaises(ValueError):swatch(data,cam)
        small=start({"idle":{"width":[7,10,14]},"attack":{"width":[7,10,14]}})
        large=start({"idle":{"width":[7,10,23]},"attack":{"width":[7,10,23]}})
        self.assertEqual(small.shape,(45,18,5))
        self.assertTrue((np.diff(small[:,:,1],axis=1)>0).all())
        self.assertGreater(large[0,2,3],small[0,2,3])
        self.assertTrue(np.array_equal(large[:,0],small[:,0]))