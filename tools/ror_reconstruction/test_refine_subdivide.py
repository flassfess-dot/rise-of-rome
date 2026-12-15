"""Tests for motion-preserving edge splits and immutable comparison choices."""
from pathlib import Path
from tempfile import TemporaryDirectory
import itertools
import unittest

import numpy as np
import torch
import trimesh

from refine_guard_correct import project_shape
from refine_review import restore_selection,regressions
from refine_subdivide import edge_ids,triangles,insert,midpoint_weights,split_uv


class SubdivisionTests(unittest.TestCase):
    def test_all_eight_splits_preserve_area_and_winding(self):
        points=np.array([[0.,0.,0.],[3.,0.,0.],[1.,2.,0.]])
        edges=np.array([[0,1],[1,2],[0,2]])
        face=np.array([[0,1,2]])
        for keep in itertools.product((False,True),repeat=3):
            pairs=edges[list(keep)]
            positions=np.vstack([points,points[pairs].mean(1)])
            middle=edge_ids(face,pairs,len(points))
            new=triangles(positions,face,middle)
            self.assertEqual(len(new),1+sum(keep))
            a,b,c=positions[new].transpose(1,0,2)
            area=np.cross(b-a,c-a)[:,2]
            self.assertTrue((area>0).all())
            self.assertAlmostEqual(area.sum(),6.)
            np.testing.assert_array_equal(np.unique(new),np.arange(len(positions)))

    def test_uv_duplicates_share_a_single_skinned_midpoint(self):
        from refine_fit import Skin
        mesh=trimesh.creation.box(extents=(3.,2.,4.))
        n=len(mesh.vertices)
        ids=np.zeros((n,4),int)
        ids[:,0]=np.arange(n)%4
        weights=np.zeros_like(ids,float)
        weights[:,0]=1.
        translations=np.arange(3*4*3).reshape(3,4,3)*.07
        rig=Skin(["a","b","c","d"],[-1,0,0,1],np.zeros((4,3)),np.zeros((4,3)),ids,weights,
                 np.broadcast_to(np.eye(3),(3,4,3,3)).copy(),translations)
        pairs=mesh.edges_unique[::2]
        js,w,err=midpoint_weights(mesh,rig,pairs)
        self.assertLess(float(err.max()),1.e-6)
        np.testing.assert_allclose(w.sum(1),1.)
        self.assertTrue((w>=0).all())
        out,bones=insert(mesh,rig,pairs,js,w)
        self.assertTrue(out.is_watertight and out.is_volume)
        self.assertEqual(out.euler_number,mesh.euler_number)
        np.testing.assert_allclose(bones.points(out.vertices)[:,n:],rig.points(mesh.vertices)[:,pairs].mean(2))
        weld=mesh.faces.ravel()
        faces=np.arange(len(weld)).reshape(-1,3)
        uv=np.arange(2*len(weld)).reshape(-1,2)/100.
        full,f,tex=split_uv(out,pairs,weld,faces,uv)
        self.assertEqual(len(full),len(weld)+2*len(pairs))
        np.testing.assert_array_equal(weld,full[:len(weld)])
        np.testing.assert_array_equal(uv,tex[:len(weld)])
        self.assertEqual(len(f),len(out.faces))
        for added in range(n,len(out.vertices)):
            where=np.flatnonzero(full==added)
            self.assertEqual(len(where),2)
            self.assertFalse(np.array_equal(tex[where[0]],tex[where[1]]))

    def test_deleting_a_complete_shell_keeps_the_other_uv_coordinates(self):
        from refine_islands import subset
        from refine_subdivide import write_split
        from refine_fit import Skin
        from rig_gltf import TO_GLTF,save_glb,read_glb,accessor
        first=trimesh.creation.box(extents=(2.,1.,3.))
        second=trimesh.creation.box(extents=(.2,.3,.2))
        second.apply_translation([3.,0.,0.])
        mesh=trimesh.util.concatenate([first,second])
        n=len(mesh.vertices)
        w=np.zeros((n,4))
        w[:,0]=1.
        skin=Skin(["root"],[-1],None,None,np.zeros_like(w,dtype=int),w,None,None)
        removed=[np.arange(len(first.vertices),n)]
        out,rig=subset(mesh,skin,removed)
        attrs={}
        tree=dict(asset=dict(version="2.0"),bufferViews=[],accessors=[],
                  meshes=[dict(primitives=[dict(indices=0,attributes=attrs)])])
        uv=np.arange(n*2).reshape(n,2)/50.
        buffers=bytearray()
        for key,data,kind in [("indices",mesh.faces.reshape(-1,1),"SCALAR"),
                ("POSITION",mesh.vertices@TO_GLTF.T,"VEC3"),("NORMAL",mesh.vertex_normals@TO_GLTF.T,"VEC3"),
                ("TEXCOORD_0",uv,"VEC2"),("WEIGHTS_0",skin.weights,"VEC4"),("JOINTS_0",skin.ids,"VEC4")]:
            i=len(tree["accessors"])
            if i:attrs[key]=i
            integer=key in ("indices","JOINTS_0")
            raw=data.astype("<u4" if integer else "<f4").tobytes()
            tree["bufferViews"].append(dict(buffer=0,byteOffset=len(buffers),byteLength=len(raw)))
            tree["accessors"].append(dict(bufferView=i,componentType=5125 if integer else 5126,type=kind,count=len(data)))
            buffers.extend(raw)
        with TemporaryDirectory() as tmp:
            src,dest=Path(tmp)/"source.glb",Path(tmp)/"dest.glb"
            save_glb(tree,buffers,src)
            write_split(src,dest,1.,out,rig,None)
            edited,data=read_glb(dest)
            np.testing.assert_array_equal(accessor(edited,data,0).reshape(-1,3),out.faces)
            np.testing.assert_allclose(accessor(edited,data,attrs["TEXCOORD_0"]),uv[:len(out.vertices)])
            with self.assertRaises(ValueError):write_split(src,dest,1.,mesh,skin,None)

    def test_local_projection_corrects_only_the_involved_controls(self):
        v=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[2.,2.,2.]])
        field=torch.eye(3,4).expand(1,4,3,4)
        delta=torch.zeros((2,4,3))
        delta[0,1,0]=-.40
        delta[1,2,1]=-.60
        w=torch.tensor([[1.,0.]])
        xyz=(v+delta[0])[None]
        # An edge at the motion sample and a triangle on the second control.
        project_shape(delta,field,v[None],w,v,xyz,[torch.tensor([[2,0,1,2]])],[torch.tensor([[0,0,1]])])
        first,second=v+delta
        self.assertAlmostEqual(float((first[1]-first[0]).norm()),.745,places=5)
        normal=torch.linalg.cross(second[1]-second[0],second[2]-second[0])
        self.assertGreater(float(normal[2]),.50)
        torch.testing.assert_close(delta[:,3],torch.zeros((2,3)))
        torch.testing.assert_close(delta[0,2],torch.zeros(3))

    def test_separating_planes_respect_nonuniform_skinning(self):
        from refine_isolated import projections
        xyz=np.array([[0.,0.,0.],[1.,0.,0.],[.5,1.,0.],
                      [.5,.2,-.01],[.5,.1,1.],[.5,.9,1.]])
        linear=np.repeat(np.eye(3)[None],len(xyz),axis=0)
        linear[3:,2,2]=.70
        choices=projections(xyz,linear,margin=.012)
        changes=np.linalg.norm(choices.reshape(len(choices),-1),axis=1)
        self.assertTrue((np.diff(changes)>=-1.e-10).all())
        shifted=xyz+(linear@choices[0,...,None])[...,0]
        self.assertGreaterEqual(shifted[3:,2].min()-shifted[:3,2].max(),.01199)
        with self.assertRaises(ValueError):projections(shifted,linear,margin=.012)
        with self.assertRaises(ValueError):projections(xyz,linear,margin=-.1)

    def test_new_dense_findings_do_not_rewind_the_comparison(self):
        def row(tag):
            return dict(version=tag,name="a",glb=tag,after=dict(mean=.98),reference="source",samples=180,
                        total_pairs=0,peak_pairs=0,topology=dict(rest_crossing_pairs=0),regressions=[])
        old,new=row("old"),row("new")
        prior=dict(variants={"a":[old,new]},pending=[])
        current=dict(new,dense=dict(peak=3,total=14),regressions=["late"])
        models=dict(a=[current,old])
        restore_selection(models,prior)
        picked=models["a"][-1]
        self.assertEqual(picked["version"],"new")
        self.assertEqual(picked["dense"]["total"],14)
        self.assertEqual(picked["regressions"],[])
        for changed in [dict(new,glb="other"),dict(new,samples=144),dict(new,after=dict(mean=.99))]:
            with self.assertRaises(ValueError):restore_selection(dict(a=[old,changed]),prior)
        with self.assertRaises(ValueError):restore_selection(dict(a=[old]),prior)

    def test_new_dense_regressions_are_rejected_even_when_the_coarse_counts_tie(self):
        t=dict(rest_crossing_pairs=0,boundary_edges=0,edges_over_two_faces=0,**{"rest_area_under_1e-12_m2":0})
        base=dict(samples=180,peak_pairs=2,hits=1,total_pairs=2,topology=t,loop=0.,reference="a",
                  after=dict(mean=.98,worst=.94,bottom=.95,rgb_mae=17.),
                  dense=dict(substeps=16,peak=3,total=7,hits=4))
        for more in [dict(total=9),dict(peak=4),dict(hits=5)]:
            self.assertTrue(regressions(base,dict(base,dense=dict(base["dense"],**more))))
        self.assertTrue(regressions(base,dict(base,dense=None)))
        self.assertFalse(regressions(base,base))


if __name__=="__main__":
    unittest.main()
