"""Tests for openings measured on native pixel masks and the welded rig."""
from copy import deepcopy
import unittest

import numpy as np
from PIL import Image
import torch
import trimesh

from refine_fit import Skin
from refine_opening_field import rays
from refine_opening_review import evaluate
from refine_opening_skin import clean,merge,restore_order,interpolate
from refine_opening_uv import align,fill_walls
from refine_review import valid_openings


class OpeningTests(unittest.TestCase):
    def test_persistence(self):
        xyz=np.stack(np.indices((7,7,7)),axis=-1).astype(float)
        seen=np.zeros((1,7,7),int)
        seen[0,1:4,2:5]=28
        seen[0,6,6]=45
        def run(x,y):
            return rays(xyz,np.zeros((4,4,4,3)),np.eye(3)[None],seen,[[0,x,y]],28,[0,0])
        field,evidence=run(4,1)
        self.assertEqual(evidence[0]["samples"],9*28)
        self.assertTrue((field[4,1,:]>0).all())
        self.assertTrue((field[1,4,:]<0).all())
        self.assertTrue((field[6,6,:]<0).all())
        with self.assertRaises(ValueError):run(6,6)
        seen[0,1,4]=27
        with self.assertRaises(ValueError):run(4,1)

    def test_winding(self):
        mesh=trimesh.creation.box()
        faces=np.roll(mesh.faces[::-1],1,axis=1)
        n=len(mesh.vertices)
        self.assertTrue(np.array_equal(align(mesh.faces,faces,np.arange(n)),mesh.faces))
        order,src,count=restore_order(mesh,mesh.vertices,faces,np.arange(len(faces))[::-1])
        np.testing.assert_array_equal(order,mesh.faces)
        np.testing.assert_array_equal(src,np.arange(count))
        with self.assertRaises(ValueError):align(mesh.faces,faces[:,::-1],np.arange(n))
        with self.assertRaises(ValueError):
            restore_order(mesh,mesh.vertices,faces[:,::-1],np.arange(len(faces))[::-1])

    def test_uv_padding(self):
        texture=np.zeros((8,8,3),np.uint8)
        texture[5:7,5:7]=[108,138,20]
        texture[:4,:,1]=191
        rays=torch.tensor([[.78,.78],[.4,.4]])
        result,stats=fill_walls(texture,rays,4)
        self.assertEqual(stats,dict(rays=1,observed=4,side=4))
        np.testing.assert_array_equal(result[:4],texture[:4])
        self.assertTrue(np.all(result[4:,4:]==[108,138,20]))
        with self.assertRaises(ValueError):fill_walls(texture,rays[1:],4)

    def test_delta(self):
        images=[]
        for mask in [[255,0,255,0,255],[0,255,255,0,255],[255,0,127,128,255]]:
            im=Image.new("RGBA",(5,1))
            im.putalpha(Image.fromarray(np.array([mask],np.uint8)))
            images.append(im)
        counts,scores=evaluate(images)
        self.assertEqual(counts,[2,2,1,1])
        np.testing.assert_allclose(scores,[.5,.5])

    def test_interpolation_and_merge(self):
        mesh=trimesh.creation.icosphere(subdivisions=1)
        n=len(mesh.vertices)
        count=4
        weights=np.zeros((n,count))
        weights[:,0]=1.
        pos=np.zeros((2,count,3))
        pos[1,:,2]=.34
        skin=Skin(list("abcd"),[-1,0,0,0],np.zeros((4,3)),np.zeros((4,3)),
                  np.tile(np.arange(count),(n,1)),weights,
                  np.tile(np.eye(3),(2,count,1,1)),pos)
        shape=np.tile(mesh.vertices[None],(2,1,1))*.02
        def split(j,near=False):
            a,b,c=mesh.faces[j]
            center=mesh.vertices[[a,b,c]].mean(0)
            if near:center=.999*mesh.vertices[a]+.001*center
            v=np.vstack((mesh.vertices,center))
            f=np.array([[a,b,n],[b,c,n],[c,a,n]])
            original=np.delete(np.arange(len(mesh.faces)),j)
            combined=np.vstack([mesh.faces[original],f])
            rig,sh,new,_=interpolate(mesh,skin,shape,v,combined,np.r_[original,[j]*3])
            np.testing.assert_allclose(sh[:,n],center[None]*np.ones((2,1))*.02)
            np.testing.assert_allclose(rig.weights.sum(1),1.)
            if near:
                used,tri,_=clean(v,combined,new,.003,.003)
                np.testing.assert_array_equal(used,np.arange(n))
                self.assertEqual(len(tri),len(mesh.faces))
            return dict(original=original,v=v,faces=f,mapping=np.r_[np.arange(n),-1],
                        bones=rig.ids,weights=rig.weights,shape=sh)
        split(3,True)
        left,right=split(0),split(68)
        updated,rig,sh,index,used=merge(mesh,skin,shape,[left,right])
        self.assertTrue(updated.is_volume)
        np.testing.assert_array_equal(updated.faces[:len(index)],mesh.faces[index])
        np.testing.assert_array_equal(used,np.arange(n+2))
        np.testing.assert_array_equal(sh[:,:n],shape)
        np.testing.assert_array_equal(rig.weights[:n],skin.weights)
        with self.assertRaises(ValueError):merge(mesh,skin,shape,[left,left])

    def test_audit(self):
        anchors=[dict(view=i,x=2,y=3,pixels=9,samples=300) for i in [3,4]]
        a=dict(anchors=anchors,settings=dict(seeds=[[3,2,3],[4,2,3]]),removed_volume=1.,
               new_faces=4,removed_faces=2,new_vertices=1)
        opening=dict(period=45,source="a"*64,output="b"*64,fixed=2,remap="c"*64,
                     views=32,samples=5760,contacts=0,threshold=28,maximum_px=.02,area_min=.1,
                     tile=dict(side=32,observed=23,rays=26),components=1,original_faces=12,
                     vertices=9,faces=14,preserved=10,new_vertices=1,euler=2,regions=[a])
        meta=dict(openings=opening,parent=dict(hash="a"*64),texture=dict(rays=300),
                  attachment=dict(kind="axle",locked=2,source="a"*64,output="b"*64))
        case=dict(corrective=meta,glb="b"*64,samples=180,
                  topology=dict(component_vertices=[9],vertices_after_weld=9,faces=14))
        self.assertTrue(valid_openings(case))
        for key,bad in [("samples",5759),("fixed",1),("threshold",20),("euler",0),
                        ("preserved",9),("contacts",1),("remap","missing")]:
            other=deepcopy(case)
            other["corrective"]["openings"][key]=bad
            self.assertFalse(valid_openings(other),key)
        anchors[0]["samples"]=240
        self.assertFalse(valid_openings(case))